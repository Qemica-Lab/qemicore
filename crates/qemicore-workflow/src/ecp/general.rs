//! def2-SVP / def2-TZVP jobs with the def2 ECP: valence HF and Kohn–Sham
//! energies, analytic gradients, optimizations, harmonic frequencies and
//! single-point properties on the general semilocal evaluator (s–f projectors, no atom, AO or exponent
//! envelope).
//!
//! The basis name selects its potential, as LANL2DZ's does: H–Kr centres are
//! all-electron (zero core), Rb–La and Hf–Rn carry the def2 (Stuttgart–Köln)
//! ECP bound to their valence orbitals by content hash. The pair, its data
//! hash, licence, citations, removed core electrons and effective charges
//! are recorded in the plan and in the result's `ecp` block exactly as for
//! the LANL2DZ pairs.
//!
//! ECP-RKS/UKS (since 2026-10-26) put the same model Hamiltonian under the
//! native exchange-correlation quadrature of the paired route: physical
//! nuclei set the molecular grid (reviewed to radon), the functional sees the
//! valence density only (no core correction), and a hybrid scales the native
//! dense exchange. Named SVWN, PBE, PBE0, B3LYP (VWN5) and BLYP, or an
//! explicit mixture of their components, were validated against PySCF fed
//! these basis and ECP numbers (`tests/fixtures/def2-ecp-ks`).
//!
//! Gradients (since 2026-10-26) are assembled from the ordinary analytic
//! derivative integrals — kinetic, overlap and two-electron, and for KS the
//! XC basis and grid response — plus the general evaluator's directional
//! model attraction (`qemicore_scf::model::gradient::ordinary`), so every
//! molecule the energy admits has one: f-shell centres (Ag, Au, Ba), def2-TZVP
//! iodine, PbH3 and larger. Cartesian geometry optimization
//! (`task.prop = "optimize"`) reuses the paired route's search, controls,
//! journal and replay checks ([`super::optimization`]) with one gradient job
//! per trial; validated against PySCF in `tests/fixtures/def2-ecp-opt`.
//!
//! Single-point properties (since 2026-10-27) are the paired route's, on the
//! one converged reference of the job, with the same semantics and result
//! blocks: one electric moment per job (`dipole` … `hexadecapole`, HF and
//! KS) of the valence density and effective point ions about the physical
//! nuclear charge centre ([`super::properties`]); the static valence
//! polarizability (`engine.response = "analytic"`) of ECP-RHF/UHF/ROHF, the
//! shared coupled-perturbed solver with the general model attraction inside
//! the Fock operator ([`super::polarizability`]), and of ECP-RKS/UKS with the
//! shared coupled-perturbed Kohn–Sham solver and the valence XC kernel of the
//! job's own functional and grid (which the paired route does not have); the
//! opt-in orbital-Hessian stability analysis of HF references
//! (`engine.stability.mode = "check"`); and cube/Molden files of the valence
//! pseudo-reference with effective ion charges ([`super::exports`]). Validated against PySCF fed these basis and
//! ECP numbers in `tests/fixtures/def2-ecp-props`.
//!
//! Harmonic frequencies (since 2026-10-27, `task.prop = "frequencies"`, all
//! five methods) are central differences of these analytic gradients
//! (`engine.hessian_step`, default 5e-3 Bohr; 6N displaced references), then
//! the paired route's harmonic analysis, masses, report blocks, opt-in
//! thermochemistry and optimization verification (`engine.opt.verify`)
//! ([`super::frequencies`]); IR intensities (`engine.ir_response =
//! "finite-difference"`) difference the effective-ion dipole of the same
//! displaced references. Validated against PySCF in
//! `tests/fixtures/def2-ecp-freq`.
//!
//! Correlated energies (since 2026-10-27, `ECP-MP2`, `ECP-CCSD`,
//! `ECP-CCSD(T)`) correlate the valence HF reference of this route —
//! ECP-RHF on a closed shell, ECP-UHF on an open one — with the all-electron
//! MP2 and coupled-cluster code over the dense valence integrals and the
//! kinetic-plus-model-attraction one-electron operator; the frozen core
//! defaults to the conventional core less the ECP core
//! ([`super::correlation`]). Validated against PySCF in
//! `tests/fixtures/def2-ecp-corr`.
//!
//! Multireference energies (since 2026-10-27, `ECP-CASCI`, `ECP-CASSCF`,
//! `ECP-NEVPT2`, `ECP-CASPT2`) run the all-electron CASSCF, NEVPT2 and
//! CASPT2 — and a CASCI in the selected orbitals — on the same Hamiltonian,
//! from ECP-RHF or ECP-ROHF orbitals, in `task.active_space`
//! ([`super::multireference`]). Validated against PySCF in
//! `tests/fixtures/ecp-mr`. The LANL2DZ pairs answer the same correlated and
//! multireference methods on their own reference.
//!
//! # What is not here
//!
//! The meta-GGA and range-separated functionals (SCAN, ωB97M-V), an analytic
//! Hessian or analytic IR response (the LANL2DZ pairs' `analytic` requests),
//! resource estimates, the Kohn–Sham stability analysis
//! (as on the paired route: every probe there is the Hartree–Fock kernel),
//! field-relaxed higher moments and `esp` cubes: each is refused by name.
//! Of correlation, the energies above and their numerical gradients,
//! optimizations and frequencies ([`super::numerical`]): density-fitted,
//! ROHF-based, local (PNO), explicitly correlated, selected-CI and
//! excited-state methods, and properties of a correlated state, are refused
//! by name ([`super::correlation`] and [`super::multireference`] list
//! them).

use super::{config, exports, invalid, solve};
use crate::execute::Exports;
use qemicore_basis::{
    BasisSet,
    ecp_library::{self, Entry, PairedBasis},
};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{ecp::EcpPlan, job::JobSpec, result::CalcResult},
};
use qemicore_dft::ecp::general as dft;
use qemicore_ints::relativistic::semilocal::{Site, general};
use qemicore_mol::{Molecule, io};
use qemicore_scf::model::{extended::stability, general as model};
use qemicore_tensor::dense::Matrix;

/// Numerical-route identity of every HF job on this route.
pub(super) const CONVENTION: &str = "native-general-ecp-hf/1";
/// Numerical-route identity of every KS job on this route.
pub(super) const KS_CONVENTION: &str = "native-general-ecp-ks/1";
/// What the gradient block's convention says on this route.
pub(super) const GRADIENT_CONVENTION: &str = "native-general-ecp-hf-stationary/1";
/// What a KS gradient block's convention says on this route.
pub(super) const KS_GRADIENT_CONVENTION: &str = "native-general-ecp-ks-stationary/1";
/// Engine label of the route's HF jobs.
pub(super) const ENGINE: &str = "native-md/general-ecp-hf";
/// Engine label of the route's KS jobs.
pub(super) const KS_ENGINE: &str = "native-md/general-ecp-ks";
/// Properties this route answers.
pub(crate) const PROPERTIES: [&str; 9] = [
    "energy",
    "gradient",
    "optimize",
    "frequencies",
    "dipole",
    "quadrupole",
    "octupole",
    "hexadecapole",
    "polarizability",
];
/// What a def2 polarizability publishes in `unc.omitted`: the paired
/// route's statement with this route's basis.
pub(crate) const POLARIZABILITY_OMISSION: &str = "ECP static polarizability is the coupled-perturbed Hartree-Fock response of the explicit valence electrons to a uniform field. The electrons each def2 potential replaces are absent from the model and do not respond: no core polarization, core-polarization potential, effective property-operator correction or reconstructed core density is included, and neither are correlation, nuclear relaxation, vibrational or frequency-dependent contributions. def2-SVP and def2-TZVP carry polarization but no diffuse functions. This is a valence-model quantity (an all-electron one on H-Kr), not an experimental polarizability; the energy budget does not bound this tensor and its physical accuracy is not certified.";
/// What a def2 Kohn–Sham polarizability publishes in `unc.omitted`.
pub(crate) const KS_POLARIZABILITY_OMISSION: &str = "ECP static polarizability is the coupled-perturbed Kohn-Sham response of the explicit valence electrons to a uniform field, with the valence-only exchange-correlation kernel of the job's functional on the job's own grid (no core-density correction, as in the energy). The electrons each def2 potential replaces are absent from the model and do not respond: no core polarization, core-polarization potential, effective property-operator correction or reconstructed core density is included, and neither are nuclear relaxation, vibrational or frequency-dependent contributions; the grid error of the kernel is not estimated. def2-SVP and def2-TZVP carry polarization but no diffuse functions. This is a valence-model quantity (an all-electron one on H-Kr), not an experimental polarizability; the energy budget does not bound this tensor and its physical accuracy is not certified.";
/// Methods this route answers.
pub(crate) const METHODS: [&str; 5] = ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"];
/// Families on this route.
pub(crate) const FAMILIES: [&str; 2] = ["def2-SVP", "def2-TZVP"];
/// Named functionals of this route's KS jobs: the ones validated against
/// PySCF here (B3LYP is the VWN5 flavour, PySCF's `B3LYP5`).
pub(crate) const FUNCTIONALS: [&str; 5] = ["SVWN", "PBE", "PBE0", "B3LYP", "BLYP"];

pub(super) const RATIONALE: &str = "Pinned def2 basis with the def2 (Stuttgart-Koeln) ECP on Rb-La and Hf-Rn, all-electron H-Kr; physical nuclei, explicit core removal and effective-ion repulsion; general s-f projector integrals with 16/24-point radial panel comparison and no atom/AO envelope; dense HF; no physical accuracy or stability certificate";
const KS_RATIONALE: &str = "Pinned def2 basis with the def2 (Stuttgart-Koeln) ECP on Rb-La and Hf-Rn, all-electron H-Kr; physical nuclei, explicit core removal and effective-ion repulsion; general s-f projector integrals with 16/24-point radial panel comparison and no atom/AO envelope; native valence-only XC on the physical molecular grid (reviewed H-La, Hf-Rn) with fixed quadrature and explicit level shift; dense exchange for hybrids; no core-density correction, physical accuracy or stability certificate";

/// Numerical-route identity of a job on this route.
pub(super) fn convention(spec: &JobSpec) -> &'static str {
    if super::correlation::requested(spec) {
        super::correlation::CONVENTION
    } else if super::multireference::requested(spec) {
        super::multireference::CONVENTION
    } else if super::ks::requested(spec) {
        KS_CONVENTION
    } else {
        CONVENTION
    }
}

/// Engine label of a job on this route.
pub(super) fn engine(spec: &JobSpec) -> &'static str {
    if super::correlation::requested(spec) {
        super::correlation::ENGINE
    } else if super::multireference::requested(spec) {
        super::multireference::ENGINE
    } else if super::ks::requested(spec) {
        KS_ENGINE
    } else {
        ENGINE
    }
}

/// The plan rationale of a job on this route.
pub(super) fn rationale(spec: &JobSpec) -> &'static str {
    if super::correlation::requested(spec) {
        super::correlation::RATIONALE
    } else if super::multireference::requested(spec) {
        super::multireference::RATIONALE
    } else if super::ks::requested(spec) {
        KS_RATIONALE
    } else {
        RATIONALE
    }
}

/// The route as `capabilities` publishes it.
pub(crate) fn capabilities() -> serde_json::Value {
    let quadrature = general::Settings::default();
    serde_json::json!({
        "pairs": FAMILIES, "methods": METHODS, "properties": PROPERTIES,
        "elements": "H-La and Hf-Rn (Z 1-57, 72-86): all-electron H-Kr, def2 ECP on Rb-La and Hf-Rn (28, 46 or 60 core electrons)",
        "refused_elements": "Ce-Lu (their def2 ECP needs a g projector)",
        "pairing": "automatic from the basis name; the ECP, its data hash, licence, citations, removed core and effective charges are recorded in ecp.plan",
        "convention": CONVENTION, "gradient_convention": GRADIENT_CONVENTION,
        "integrals": "general semilocal evaluator: local plus s-f projectors, s-g shells, no atom/AO/exponent envelope",
        "radial_tolerance": quadrature.tolerance, "radial_rounds": quadrature.max_rounds,
        "comparison": "16- vs 24-point Gauss-Legendre panels; one site-level row per projector centre in ecp.refinement",
        "gradient_domain": "every molecule the energy admits: the ordinary analytic kinetic, overlap and two-electron derivative integrals (shells to l = 6) plus the general directional model attraction (s-g shells, s-f projectors), 3N directional assemblies on one reference",
        "optimization": {
            "prop": "optimize", "methods": METHODS,
            "coordinates": "Cartesian (qemicore_opt constrained RFO/BFGS, the paired route's controls, journal and replay checks)",
            "convention": super::optimization::GENERAL_CONVENTION,
            "ks_convention": super::optimization::GENERAL_KS_CONVENTION,
            "verification": "engine.opt.verify: the def2 frequency job at the final geometry, the paired route's semantics and block (ecp.optimization.verification)",
            "verification_convention": super::optimization::GENERAL_VERIFICATION_CONVENTION,
            "validation": "tests/fixtures/def2-ecp-opt: PySCF 2.13 analytic gradients at qemicore's optimized geometries"
        },
        "guess": "core (default) or engine.guess = \"sad\" for energies: superposed spherical valence atoms under their own ECP (NIST ASD ground configurations less the ECP core)", "fock": "dense",
        "ks": {
            "methods": ["ECP-RKS", "ECP-UKS"], "functionals": FUNCTIONALS,
            "mixtures": "explicit xc mixtures of slater, b88, pbe-x, vwn5, pw92, lyp and pbe-c",
            "convention": KS_CONVENTION, "gradient_convention": KS_GRADIENT_CONVENTION,
            "density_model": qemicore_dft::ecp::DENSITY_MODEL,
            "grid": "physical molecular grid, reviewed H-La and Hf-Rn; presets coarse/medium (default)/fine or explicit radial 1..=90 and odd degree 5..=41; fine is converged to about 1e-7 Eh on the validation set, medium to about 5e-5",
            "pbe_parametrization": "PBE and PBE0 correlation use PW92 with libxc's LDA_C_PW_MOD constants (the digits of Perdew's PBE routine), as libxc's and PySCF's PBE do; the 1992 paper's constants (LDA_C_PW) would move a heavy-atom energy by about 1e-6 to 1e-5 Eh",
            "refused_functionals": "SCAN and wB97M-V (not validated on the ECP model)",
            "validation": "tests/fixtures/def2-ecp-ks: PySCF 2.13 on qemicore's basis/ECP numbers and on qemicore's own grid points"
        },
        "electric_moments": {
            "requests": ["task.prop = dipole", "task.prop = quadrupole", "task.prop = octupole", "task.prop = hexadecapole"],
            "methods": METHODS, "published": "the requested rank only",
            "results": ["ecp.dipole", "ecp.quadrupole", "ecp.octupole", "ecp.hexadecapole"],
            "convention": qemicore_props::ecp::CONVENTION,
            "model": "valence pseudo-density plus effective point ions of charge Z minus the replaced core (the full nuclear charge on all-electron H-Kr centres); the paired route's semantics",
            "origin": "physical nuclear charge centre",
            "field_relaxed": false,
            "validation": "tests/fixtures/def2-ecp-props: PySCF 2.13 densities on qemicore's basis/ECP numbers"
        },
        "polarizability": {
            "request": "task.prop = polarizability; engine.response = analytic",
            "methods": METHODS, "result": "ecp.polarizability",
            "convention": qemicore_props::ecp::POLARIZABILITY_CONVENTION,
            "algorithm": super::polarizability::ALGORITHM,
            "ks_algorithm": super::polarizability::KS_ALGORITHM,
            "reference": "the job's one converged valence reference, with the general model attraction (local plus s-f projectors) inside the Fock operator",
            "kohn_sham": true,
            "kohn_sham_kernel": "the valence-only exchange-correlation kernel of the job's functional, sampled on the job's own molecular grid (rebuilt; the rebuilt Fock matrices must reproduce the reported energy within 1e-8 Eh), with the functional's fraction of exact exchange; not available on the paired LANL2DZ route",
            "uncertainty_omission": POLARIZABILITY_OMISSION,
            "ks_uncertainty_omission": KS_POLARIZABILITY_OMISSION,
            "validation": "tests/fixtures/def2-ecp-props: PySCF 2.13 coupled-perturbed HF and KS (KS on qemicore's own grid) on qemicore's basis/ECP numbers"
        },
        "stability_analysis": {
            "request": "engine.stability.mode = check", "methods": ["ECP-RHF", "ECP-UHF", "ECP-ROHF"],
            "properties": ["energy", "dipole", "quadrupole"], "result": "ecp.stability",
            "kohn_sham": false,
            "validation": "tests/fixtures/def2-ecp-props: lowest orbital-Hessian eigenvalues against PySCF's stability analysis"
        },
        "exports": {
            "requests": ["task.cubes", "task.molden"], "properties": ["energy", "dipole", "quadrupole"],
            "methods": METHODS,
            "labelling": "the paired route's: valence pseudo-density and pseudo-orbitals numbered within the valence set, effective ion charges in the cube atom records and a Molden [Pseudo] section",
            "angular_momentum": "spherical d and f shells of def2 (Molden [5D] and [7F] flags); no esp cube",
            "validation": "tests/fixtures/def2-ecp-props: the Molden text read back by PySCF's loader reproduces the energy; density, spin-density and orbital cubes sampled against PySCF's fields, voxel sums plus the tail outside the box give the valence count"
        },
        "frequencies": super::frequencies::differenced::capabilities(),
        "correlation": super::correlation::capabilities(),
        "multireference": super::multireference::capabilities(),
        "numerical_derivatives": super::numerical::capabilities(),
        "unsupported": ["analytic Hessian (engine.hessian_response = analytic)", "analytic IR response (engine.ir_response = analytic)", "Raman", "resource estimates", "Kohn-Sham stability analysis", "field-relaxed higher moments", "esp cubes", "density-fitted, local, explicitly correlated, selected-CI and excited-state correlated methods, analytic correlated gradients, and higher moments of a correlated state (correlation.unsupported, multireference.unsupported; correlated and multireference gradients, optimizations, frequencies, dipoles, polarizabilities and vibrational intensities are numerical or finite-field, numerical_derivatives)", "spin-orbit", "meta-GGA and range-separated functionals"],
        "physical_accuracy_certified": false
    })
}

/// Whether a registered pair is served by this route.
pub(super) fn admits(entry: &Entry) -> bool {
    FAMILIES.contains(&entry.name)
}

/// Whether a canonical (or raw) job takes this route.
pub(super) fn route(spec: &JobSpec) -> bool {
    ecp_library::entry(&spec.method.basis).is_ok_and(admits)
}

/// Refuse, by name, everything this route does not do. Called before the
/// shared ECP validation so a refusal names the def2 route's reason.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if super::ks::requested(spec) && spec.method.xc.is_none() {
        let named = spec.method.functional.to_ascii_uppercase();
        let named = if matches!(named.as_str(), "LDA" | "LSDA") {
            "SVWN".to_owned()
        } else {
            named
        };
        if !named.is_empty() && !FUNCTIONALS.contains(&named.as_str()) {
            return Err(invalid(
                "method.functional",
                "def2-SVP/def2-TZVP ECP-RKS/UKS are validated for SVWN, PBE, PBE0, B3LYP (VWN5) and BLYP, or an explicit xc mixture of their components; meta-GGA and range-separated functionals (SCAN, wB97M-V) are not implemented on the ECP model",
            ));
        }
    }
    if !PROPERTIES
        .iter()
        .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
    {
        return Err(invalid(
            "task.prop",
            "def2-SVP/def2-TZVP ECP jobs support energy, analytic gradient, Cartesian optimization, harmonic frequencies, the dipole to hexadecapole moments and the static polarizability; resource estimates are not implemented on the def2 route (the LANL2DZ pairs have them)",
        ));
    }
    if sad(spec) && derivative(spec) {
        return Err(invalid(
            "engine.guess",
            "def2 ECP gradients, optimizations and frequencies converge their references from the core guess; engine.guess = \"sad\" applies to energies",
        ));
    }
    // Frequencies (and an optimization's harmonic verification) are judged
    // by `frequencies::validate`, with this route's own Hessian and IR words.
    // Moments, polarizability, the stability analysis and cube/Molden files
    // are judged by the shared ECP validation that follows, as on the
    // paired route.
    Ok(())
}

/// Whether a def2 job asked for the valence superposition-of-atoms guess
/// (`engine.guess = "sad"`); every other ECP job keeps the core guess.
pub(super) fn sad(spec: &JobSpec) -> bool {
    route(spec)
        && spec
            .engine
            .guess
            .as_deref()
            .is_some_and(|g| g.eq_ignore_ascii_case("sad"))
}

/// The canonical `engine.guess` of an ECP job: `"sad"` when [`sad`] holds.
pub(super) fn guess(spec: &JobSpec) -> &'static str {
    if sad(spec) { "sad" } else { "core" }
}

fn molecule(ctx: &Ctx, spec: &JobSpec) -> Result<Molecule> {
    let _parser = ctx.reserve_memory(32 << 20)?;
    let format = match spec.mol.format.as_deref() {
        Some(f) => io::Format::from_name(f)?,
        None => io::Format::classify(&spec.mol.geom)?,
    };
    io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
}

fn sites(pair: &PairedBasis) -> Vec<Site<'_>> {
    super::sites(pair)
}

/// Whether the job differentiates the energy: a gradient, an optimization
/// whose every trial is one, or a frequency job that differences them.
fn derivative(spec: &JobSpec) -> bool {
    spec.task.prop.eq_ignore_ascii_case("gradient")
        || spec.task.prop.eq_ignore_ascii_case("optimize")
        || spec.task.prop.eq_ignore_ascii_case("frequencies")
}

/// The pair and its recorded identity; refuses before any integral.
pub(super) fn load(ctx: &Ctx, spec: &JobSpec) -> Result<(PairedBasis, EcpPlan)> {
    ctx.check_cancelled()?;
    let mol = molecule(ctx, spec)?;
    let pair = ecp_library::build(ctx, &spec.method.basis, &mol)?;
    if matches!(spec.method.method.as_str(), "ECP-RHF" | "ECP-RKS")
        && !pair.occupation().is_closed_shell()
    {
        return Err(invalid(
            "mol.mult",
            "restricted ECP jobs require closed-shell valence occupation",
        ));
    }
    let quadrature = general::Settings::default();
    let identity = EcpPlan {
        resource: None,
        frequencies: super::frequencies::plan(ctx, spec, &pair)?,
        ks: if super::ks::requested(spec) {
            Some(super::ks::record(spec)?)
        } else {
            None
        },
        correlation: super::correlation_plan(spec, &pair)?,
        identity: super::config::identity(pair.entry(), spec).into(),
        basis_hash: super::basis_hash(pair.basis(), pair.molecule())?,
        physical_electrons: mol.n_electrons()?,
        removed_core_electrons: pair.removed_core_electrons(),
        alpha_electrons: pair.occupation().alpha,
        beta_electrons: pair.occupation().beta,
        effective_charges: pair
            .potentials()
            .iter()
            .map(|p| p.local().effective_charge())
            .collect(),
        // No envelope on this route: both bounds are recorded as zero.
        exponent_ratio: 0,
        scaled_displacement: 0,
        radial_tolerance: quadrature.tolerance,
        derivative_tolerance: quadrature.tolerance,
        radial_rounds: quadrature.max_rounds,
        data_license: pair.entry().license.into(),
        citations: pair.entry().citations.iter().map(|s| (*s).into()).collect(),
    };
    ctx.check_cancelled()?;
    Ok((pair, identity))
}

/// Native bytes: the solver class, dense ERIs (twice, for the gradient's
/// contraction), the integral workspace, plus the cache and replay
/// allowances every ECP job carries. A KS job prices its grid, sampled XC
/// and contributed solve through the native plan instead.
pub(super) fn required(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    let n = pair.basis().n_functions() as u64;
    let eri = n
        .checked_pow(4)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| invalid("resource", "dense ERI size overflow"))?;
    let native = if super::ks::requested(spec) {
        // The contributed solve's own quote already holds one dense ERI
        // array; the gradient contraction's second is added here.
        (64 << 20) + ks_memory(ctx, spec, pair)? + if derivative(spec) { eri } else { 0 }
    } else {
        (64 << 20)
            + general::workspace_bytes(pair.basis(), derivative(spec))?
            + if derivative(spec) { 2 * eri } else { eri }
            // The correlation stage, on top of the reference it reads.
            + super::correlation_bytes(ctx, spec, pair)?
    };
    Ok(native.max(
        super::cache_bytes(spec)?
            + super::OUTPUT_BYTES
            + crate::store::audit::REPLAY_WORKSPACE_BYTES,
    ))
}

pub(super) fn settings(spec: &JobSpec) -> model::Settings {
    model::Settings {
        scf: super::config::settings(spec).scf,
        quadrature: general::Settings::default(),
        guess: if sad(spec) {
            model::Guess::Sad
        } else {
            model::Guess::Core
        },
    }
}

fn ks_settings(spec: &JobSpec) -> dft::Settings {
    dft::Settings {
        model: settings(spec),
        level_shift: spec.engine.level_shift.unwrap_or(0.0),
    }
}

fn ks_gradient_settings(spec: &JobSpec) -> dft::gradient::Settings {
    dft::gradient::Settings {
        energy: ks_settings(spec),
    }
}

/// The native KS plan's complete admission: grid, sampled XC, contributed
/// solve (and, for a gradient, the directional and nuclear-response work).
fn ks_memory(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    ks_memory_at(ctx, spec, pair.molecule(), pair.basis(), &sites(pair))
}

fn ks_memory_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
) -> Result<u64> {
    let spin = super::ks::spin(spec);
    let grid = super::ks::grid(spec)?;
    Ok(if derivative(spec) {
        dft::gradient::work_plan(
            ctx,
            mol,
            basis,
            sites,
            ks_gradient_settings(spec),
            spin,
            grid,
        )?
        .memory_bytes
    } else {
        dft::work_plan(ctx, mol, basis, sites, ks_settings(spec), spin, grid)?.memory_bytes
    })
}

/// What a harmonic job reads from one converged gradient reference besides
/// the blocks it recorded: the spin-summed valence density (for the
/// effective-ion dipole) and, for Kohn–Sham, the functional's fraction of
/// exact exchange.
pub(super) struct Reference {
    pub density: Matrix<f64>,
    pub exact_exchange: Option<f64>,
}

/// Solve, differentiate and record one gradient of the job's family at
/// `mol`, whose shells `basis` carries (the pair's own, or a trial copy).
fn record_gradient_at(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    plan: &EcpPlan,
    result: &mut CalcResult,
) -> Result<Reference> {
    use solve::State as _;
    if super::ks::requested(spec) {
        let (_, functional) = super::ks::functional(spec)?;
        let got = dft::gradient::run(
            ctx,
            mol,
            basis,
            sites,
            ks_gradient_settings(spec),
            super::ks::spin(spec),
            functional,
            super::ks::grid(spec)?,
        )?;
        solve::record_ks_gradient(plan, result, &got)?;
        if let Some(block) = result.ecp.as_mut().and_then(|e| e.gradient.as_mut()) {
            block.convention = KS_GRADIENT_CONVENTION.into();
        }
        let reference = &got.state.reference;
        let got = Reference {
            density: reference.density(),
            exact_exchange: Some(reference.contribution().exact_exchange),
        };
        ctx.check_cancelled()?;
        return Ok(got);
    }
    let quadrature = general::Settings::default();
    let density = match spec.method.method.as_str() {
        "ECP-RHF" => {
            let state = model::gradient_rhf(ctx, mol, basis, sites, quadrature)?;
            solve::record_rhf(plan, result, &state.reference)?;
            solve::record_gradient(
                result,
                &state.gradient,
                &state.refinement,
                &state.energy_consistency_change,
            );
            state.reference.density()
        }
        "ECP-UHF" => {
            let state = model::gradient_uhf(ctx, mol, basis, sites, quadrature)?;
            solve::record_uhf(plan, result, &state.reference)?;
            solve::record_gradient(
                result,
                &state.gradient,
                &state.refinement,
                &state.energy_consistency_change,
            );
            state.reference.density()
        }
        _ => {
            let state = model::gradient_rohf(
                ctx,
                mol,
                basis,
                sites,
                quadrature,
                super::config::rohf(spec),
            )?;
            solve::record_rohf(plan, result, &state.reference)?;
            solve::record_gradient(
                result,
                &state.gradient,
                &state.refinement,
                &state.energy_consistency_change,
            );
            state.reference.density()
        }
    };
    if let Some(block) = result.ecp.as_mut().and_then(|e| e.gradient.as_mut()) {
        block.convention = GRADIENT_CONVENTION.into();
    }
    ctx.check_cancelled()?;
    Ok(Reference {
        density,
        exact_exchange: None,
    })
}

/// The trial surface of a def2 geometry search (and the displaced references
/// of a def2 Hessian): the starting pair's shells and potentials moved to
/// each trial geometry, one full gradient job per trial. A KS trial must
/// reproduce the admitted native quote.
pub(super) struct Surface {
    ks_bytes: Option<u64>,
}

impl Surface {
    pub(super) fn new(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<Self> {
        Ok(Self {
            ks_bytes: if super::ks::requested(spec) {
                Some(ks_memory(ctx, spec, pair)?)
            } else {
                None
            },
        })
    }

    /// Record the energy and gradient of the trial geometry `mol` (same
    /// ordered atoms, charge and multiplicity as the start); returns what a
    /// harmonic job reads from the reference.
    pub(super) fn evaluate(
        &self,
        ctx: &Ctx,
        spec: &JobSpec,
        pair: &PairedBasis,
        plan: &EcpPlan,
        mol: &Molecule,
        result: &mut CalcResult,
    ) -> Result<Reference> {
        ctx.check_cancelled()?;
        let initial = pair.molecule();
        if mol.charge != initial.charge
            || mol.multiplicity != initial.multiplicity
            || mol.len() != initial.len()
            || mol
                .atoms
                .iter()
                .zip(&initial.atoms)
                .any(|(a, b)| a.z != b.z)
        {
            return Err(invalid(
                "opt.geometry",
                "trial must preserve ordered physical atoms, charge and multiplicity",
            ));
        }
        // The shell list and its exponents are the pair's; only the centres
        // move. The copy is priced in the optimization's row allowance.
        let mut basis = pair.basis().clone();
        for shell in &mut basis.shells {
            shell.center = mol.atoms[shell.atom].position;
        }
        let sites = sites(pair);
        if let Some(admitted) = self.ks_bytes
            && ks_memory_at(ctx, spec, mol, &basis, &sites)? != admitted
        {
            return Err(invalid(
                "opt.memory",
                "same-topology KS trial changed its admitted native gradient quote",
            ));
        }
        let mut trial = plan.clone();
        trial.basis_hash = super::basis_hash(&basis, mol)?;
        let reference = record_gradient_at(ctx, spec, mol, &basis, &sites, &trial, result)?;
        result.diag.converged = true;
        ctx.check_cancelled()?;
        Ok(reference)
    }
}

/// Solve and record one canonical KS single point: the energy and the
/// moment or files the job asked for.
fn run_ks(ctx: &Ctx, spec: &JobSpec, result: &mut CalcResult) -> Result<Exports> {
    let (pair, plan) = load(ctx, spec)?;
    let mut files = exports::plan(ctx, spec, &pair)?;
    let sites = sites(&pair);
    let (mol, basis) = (pair.molecule(), pair.basis());
    let (_, functional) = super::ks::functional(spec)?;
    let got = dft::run(
        ctx,
        mol,
        basis,
        &sites,
        ks_settings(spec),
        super::ks::spin(spec),
        functional,
        super::ks::grid(spec)?,
    )?;
    solve::record_ks(&plan, result, &got)?;
    // The KS record carries its own uncalibrated-accuracy warning and omission.
    solve::record_ks_moments(ctx, spec, &pair, &files, result, &got.state)?;
    super::polarizability::record_ks(ctx, spec, &pair, result, &got.state)?;
    ctx.check_cancelled()?;
    files.take(exports::LOCATION)
}

/// Solve and record one canonical job; returns the cube and Molden files it
/// asked for (none for a derivative job, which may not ask).
pub(super) fn run(ctx: &Ctx, spec: &JobSpec, result: &mut CalcResult) -> Result<Exports> {
    // A correlated or multireference derivative is numerical
    // ([`super::numerical`]); only the reference methods have the analytic
    // derivatives here.
    if derivative(spec) && !super::numerical::requested(spec) {
        let (pair, plan) = load(ctx, spec)?;
        if spec.task.prop.eq_ignore_ascii_case("optimize") {
            super::optimization::run_general(ctx, spec, &pair, &plan, result)?;
            return Ok(Exports::default());
        }
        if spec.task.prop.eq_ignore_ascii_case("frequencies") {
            super::frequencies::evaluate(ctx, spec, &pair, &plan, result)?;
            if !super::ks::requested(spec) {
                solve::warnings(result);
            }
            ctx.check_cancelled()?;
            return Ok(Exports::default());
        }
        let sites = sites(&pair);
        record_gradient_at(
            ctx,
            spec,
            pair.molecule(),
            pair.basis(),
            &sites,
            &plan,
            result,
        )?;
        if !super::ks::requested(spec) {
            solve::warnings(result);
        }
        ctx.check_cancelled()?;
        return Ok(Exports::default());
    }
    if super::ks::requested(spec) {
        return run_ks(ctx, spec, result);
    }
    let (pair, plan) = load(ctx, spec)?;
    if super::correlation::requested(spec) || super::multireference::requested(spec) {
        let reference = super::correlation::Reference::General(settings(spec));
        if super::numerical::requested(spec) {
            super::numerical::run(ctx, spec, &pair, &plan, reference, result)?;
        } else if super::correlation::requested(spec) {
            super::correlation::run(ctx, spec, &pair, &plan, reference, result)?;
        } else {
            super::multireference::run(ctx, spec, &pair, &plan, reference, result)?;
        }
        solve::warnings(result);
        ctx.check_cancelled()?;
        return Ok(Exports::default());
    }
    let mut files = exports::plan(ctx, spec, &pair)?;
    let sites = sites(&pair);
    let (mol, basis) = (pair.molecule(), pair.basis());
    let settings = settings(spec);
    // Opt-in, after the reference and its properties are recorded: the
    // analysis reads the converged state and changes nothing reported. Only
    // the SCF controls of the extended settings are read.
    let analysis = config::stability(spec);
    let controls = config::settings(spec);
    match spec.method.method.as_str() {
        "ECP-RHF" => {
            let state = model::run_rhf(ctx, mol, basis, &sites, settings)?;
            solve::record_energy(ctx, spec, &pair, &files, &plan, result, &state)?;
            if let Some((family, stability)) = analysis {
                let report = stability::rhf(ctx, mol, basis, &state, controls, stability)?;
                solve::record_stability(result, &report, family, stability)?;
            }
        }
        "ECP-UHF" => {
            let state = model::run_uhf(ctx, mol, basis, &sites, settings)?;
            solve::record_energy(ctx, spec, &pair, &files, &plan, result, &state)?;
            if let Some((family, stability)) = analysis {
                let report = stability::uhf(ctx, mol, basis, &state, stability)?;
                solve::record_stability(result, &report, family, stability)?;
            }
        }
        _ => {
            let state =
                model::run_rohf(ctx, mol, basis, &sites, settings, super::config::rohf(spec))?;
            solve::record_energy(ctx, spec, &pair, &files, &plan, result, &state)?;
            if let Some((family, stability)) = analysis {
                let report = stability::rohf(ctx, mol, basis, &state, stability)?;
                solve::record_stability(result, &report, family, stability)?;
            }
        }
    }
    solve::warnings(result);
    ctx.check_cancelled()?;
    files.take(exports::LOCATION)
}
