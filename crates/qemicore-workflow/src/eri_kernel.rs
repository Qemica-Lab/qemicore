//! The opt-in four-centre integral kernel: `engine.eri_kernel = "matrix"`.
//!
//! The kernel is [`qemicore_ints::EriKernel::Matrix`], validated where it
//! lives (`qemicore-ints`, the matrix-form module of the native engine and
//! its tests). The scalar kernel is the default and the kernel of every
//! recorded number; this module is the job layer's side of the other one:
//! which requests may name it and what a result says.
//!
//! # What runs
//!
//! With `"matrix"` the job's self-consistent field runs on
//! [`qemicore_ints::MdKernelEngine`]: the stored exact integrals (the
//! packed four-centre array of `engine.fock = "dense"`) and the
//! integral-direct Fock build (`"direct"`) are evaluated by the matrix-form
//! kernel. MP2, coupled cluster and CASSCF read the array the field kept, so
//! their integrals are the same ones. The integrals agree with the default
//! kernel's to rounding and not to the bit, so the job is a different
//! calculation with its own run id, and its `run.engine` is
//! `native-md-matrix`.
//!
//! # What is refused
//!
//! `validate_request` is a positive list, passed by every entry point
//! before a route is chosen: single-point energies of an isolated molecule
//! by Hartree–Fock, Kohn–Sham, MP2, CCSD, CCSD(T) and CASSCF, with SCF
//! controls, the Fock build, the quadrature and a dispersion correction.
//! Refused under the member's name: every other property (gradients,
//! Hessians and response take derivative integrals from the default kernel;
//! the mix was not tested); a fitted Fock build, named or resolved, which
//! evaluates no four-centre integral, so the choice would change nothing; a
//! range-separated functional, whose attenuated integrals the kernel does
//! not evaluate, and every other functional or member with a two-electron
//! route of its own; a correlated method on the direct build, which holds
//! no stored integrals; ECP and X2C Hamiltonians, cells, environments and
//! everything else the list does not name.
//!
//! # Identity
//!
//! `"scalar"` is written as absent and `"matrix"` as itself, so a job that
//! does not name the matrix kernel has the document it always had.

use qemicore_common::schema::job::JobSpec;
use qemicore_common::{QError, Result};
use qemicore_ints::EriKernel;
use qemicore_scf::driver::{FockBuild, ScfSettings};

/// The member.
pub(crate) const FIELD: &str = "engine.eri_kernel";

/// Its spellings: [`EriKernel::Scalar`] and [`EriKernel::Matrix`].
pub const KERNELS: [&str; 2] = ["scalar", "matrix"];

/// What the result's `run.engine` says on the matrix kernel
/// ([`qemicore_ints::MdKernelEngine`]'s name).
pub const ENGINE: &str = "native-md-matrix";

/// What the kernel is worth, as measured with the method's own example
/// (`qemicore-ints/examples/eri_kernel_timing.rs`) on a loaded machine.
pub const MEASURED: &str = "the packed four-centre build of alanine dipeptide in cc-pVDZ took \
    8.49 s against 14.75 s on one core (1.74 times faster) and 1.51 s against 3.44 s on 14 \
    threads (2.3 times); ethanol 1.9 times, water 1.6 times. Measured on a loaded machine. Still \
    above libcint's 5.2 s for the same single-core build. The integrals of the two kernels agree \
    to 2.3e-15 or better";

/// What the kernel does not have.
pub const NOT_DONE: &str = "special kernels for s and p shells and screening of primitive \
    quartets are not implemented; the kernel evaluates Coulomb values only, so derivative, \
    range-separated, three- and two-centre fitting, geminal and ECP integrals stay on the default \
    kernel";

/// What a plan does not count.
pub const PLAN_GAP: &str = "the plan's memory figure is the default kernel's: the matrix form of \
    the shell pairs, held beside the pair list for the duration of the build, is not in it (the \
    library offers no estimate before the pairs are built; the packed build checks those bytes \
    against the budget itself, when it has them)";

const HINT: &str = "the matrix-form kernel is wired on single-point energies of an isolated \
    molecule (task.prop = \"energy\"): Hartree-Fock and Kohn-Sham (method.method HF, RHF, UHF or \
    ROHF) on the stored or the direct Fock build, and MP2, CCSD, CCSD(T) and CASSCF on the \
    stored integrals, with SCF controls, engine.fock, engine.grid and method.dispersion only. \
    Drop the named member, or drop engine.eri_kernel for the default kernel";

/// Why a functional with a two-electron route of its own is refused.
const OWN_ROUTE: &str = "a range-separated hybrid evaluates attenuated four-centre integrals, \
    which the matrix-form kernel does not (the library refuses the direct build of one), and a \
    functional with nonlocal correlation runs on a route of its own; drop engine.eri_kernel";

/// Members of `task` a job on the kernel reads beyond the plain single
/// point's: the active space of a CASSCF.
const TASK: [&str; 4] = ["prop", "intent", "experiment", "active_space"];

/// Members of `method` a job on the kernel reads.
const METHOD: [&str; 8] = [
    "method",
    "functional",
    "xc",
    "basis",
    "frozen_core",
    "multireference",
    "dispersion",
    "dispersion_parameters",
];

/// Members of `engine` it reads: the SCF controls (the second-order solver
/// and the stability block among them, which are written back on every
/// canonical document), the Fock build and the quadrature.
const ENGINE_MEMBERS: [&str; 11] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "second_order",
    "stability",
    "grid",
    "eri_kernel",
];

/// The mean-field methods, which run on either exact build.
const MEAN_FIELD: [&str; 4] = ["HF", "RHF", "UHF", "ROHF"];

/// The correlated methods that read the stored exact integrals.
const CORRELATED: [&str; 4] = ["MP2", "CCSD", "CCSD(T)", "CASSCF"];

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: FIELD.into(),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The kernel a job names; the scalar kernel when it names none.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for an unknown spelling.
pub(crate) fn kernel(spec: &JobSpec) -> Result<EriKernel> {
    match spec.engine.eri_kernel.as_deref() {
        None => Ok(EriKernel::Scalar),
        Some(name) if name.eq_ignore_ascii_case(KERNELS[0]) => Ok(EriKernel::Scalar),
        Some(name) if name.eq_ignore_ascii_case(KERNELS[1]) => Ok(EriKernel::Matrix),
        Some(name) => Err(invalid(format!(
            "expected \"{}\" or \"{}\"; got {name:?}",
            KERNELS[0], KERNELS[1]
        ))),
    }
}

/// Whether the job names the matrix-form kernel. A spelling the door
/// refuses counts as none.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    kernel(spec).is_ok_and(|kernel| kernel == EriKernel::Matrix)
}

/// The door every entry point passes before routing.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for an unknown spelling;
/// [`QError::Unsupported`] naming the member and the part of the request
/// the matrix-form kernel is not wired with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if spec.engine.eri_kernel.is_none() {
        return Ok(());
    }
    if kernel(spec)? == EriKernel::Scalar {
        return Ok(());
    }
    let subject = format!("{FIELD} = \"{}\"", KERNELS[1]);
    if let Some(member) =
        crate::mp2_variants::outside_single_point_with(spec, &TASK, &METHOD, &ENGINE_MEMBERS)?
    {
        return Err(refuse(format!("{subject} on a job with {member}"), HINT));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    let mean_field = MEAN_FIELD.contains(&method.as_str());
    if !mean_field && !CORRELATED.contains(&method.as_str()) {
        return Err(refuse(
            format!("{subject} with method.method = {:?}", spec.method.method),
            HINT,
        ));
    }
    if crate::ecp::requested(spec) {
        return Err(refuse(
            format!("{subject} on an effective-core-potential route"),
            "the ECP routes build their own integrals, on the default kernel; the kernel was \
             not run with them. Drop engine.eri_kernel",
        ));
    }
    if spec.task.active_space.is_some() && method != "CASSCF" {
        return Err(refuse(
            format!("{subject} on a job with task.active_space"),
            HINT,
        ));
    }
    if spec.method.multireference.is_some() && method != "CASSCF" {
        return Err(refuse(
            format!("{subject} on a job with method.multireference"),
            HINT,
        ));
    }
    match spec.engine.fock.as_deref() {
        Some(name) if name.eq_ignore_ascii_case("df") => {
            return Err(refuse(
                format!("{subject} with engine.fock = \"df\""),
                "a density-fitted Fock build evaluates three- and two-centre integrals and no \
                 four-centre one, so the kernel would change nothing and the job would be the \
                 default one under another identity. Drop engine.eri_kernel, or name \
                 engine.fock = \"dense\" or \"direct\"",
            ));
        }
        Some(name) if name.eq_ignore_ascii_case("direct") && !mean_field => {
            return Err(refuse(
                format!("{subject} with engine.fock = \"direct\" on a {method} job"),
                "a correlated method reads the stored exact integrals, and the direct build \
                 stores none: the correlated step would evaluate its own. The kernel is offered \
                 for MP2, CCSD, CCSD(T) and CASSCF on the stored integrals (engine.fock absent \
                 or \"dense\"), and on the direct build for Hartree-Fock and Kohn-Sham",
            ));
        }
        _ => {}
    }
    let name = spec.method.functional.trim();
    if crate::double_hybrid::named(spec).is_some() || crate::double_hybrid::resembles(name) {
        return Err(refuse(
            format!("{subject} with the double hybrid {name}"),
            "a double hybrid runs on a route of its own, which was not run on the kernel; drop \
             engine.eri_kernel",
        ));
    }
    if let Some(own) = crate::mean_field::named(spec).filter(|named| named.is_energy_only()) {
        return Err(refuse(
            format!("{subject} with the {} functional", own.label()),
            OWN_ROUTE,
        ));
    }
    // The molecular table says what the job names; a name it does not know
    // is refused by the resolver in its own words.
    if let Ok(Some((label, functional))) = crate::execute::select_functional(spec, &mut Vec::new())
        && (functional.range_separation().is_some() || functional.nonlocal_correlation().is_some())
    {
        return Err(refuse(
            format!("{subject} with the functional {label}"),
            OWN_ROUTE,
        ));
    }
    Ok(())
}

/// The check that needs the resolved Fock build: a job that names no build
/// and resolves to the fitted one (the default above the size where the
/// dense array stops being it) would run without a four-centre integral.
///
/// # Errors
/// [`QError::Unsupported`] naming the member.
pub(crate) fn settle(spec: &JobSpec, scf: &ScfSettings) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    if let FockBuild::DensityFitted { auxiliary } = scf.fock {
        return Err(refuse(
            format!(
                "{FIELD} = \"{}\" on a job whose Fock build resolves to the density-fitted one \
                 (over {auxiliary})",
                KERNELS[1]
            ),
            "at this size the default build is the fit, which evaluates no four-centre \
             integral, so the kernel would change nothing. Name engine.fock = \"dense\" or \
             \"direct\", or drop engine.eri_kernel",
        ));
    }
    Ok(())
}

/// Write the kernel into the canonical document: `"matrix"` for a job that
/// names it, absence for every other, the scalar kernel spelled out
/// included.
pub(crate) fn write_back(spec: &JobSpec, canonical: &mut JobSpec) {
    canonical.engine.eri_kernel = requested(spec).then(|| KERNELS[1].to_owned());
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "member": FIELD,
        "values": KERNELS,
        "default": KERNELS[0],
        "library": "qemicore_ints::EriKernel, qemicore_ints::MdEngine::with_kernel (MdKernelEngine), qemicore_ints::Direct::with_kernel",
        "matrix": "the McMurchie-Davidson contraction as matrix products: per shell pair, Hermite expansion matrices with norms and the pure transform folded in; Hermite Coulomb integrals for a run of primitive quartets at once over a batched Boys ladder. The same integrals over the same primitive pairs under the same Schwarz bounds, summed in another order: equal to the default kernel's to rounding, not to the bit, and the same bits at any thread count",
        "applies_to": "the stored exact four-centre integrals (engine.fock = dense) and the integral-direct Fock build (direct) of the job's self-consistent field; MP2, CCSD, CCSD(T) and CASSCF read the stored array the field kept",
        "stays_on_default_kernel": NOT_DONE,
        "measured": MEASURED,
        "request": "a single-point energy of an isolated molecule (task.prop = energy): method.method HF, RHF, UHF or ROHF, with or without method.functional or method.xc, on engine.fock dense or direct; MP2, CCSD, CCSD(T) and CASSCF on engine.fock dense; with SCF controls, engine.grid, method.dispersion, method.frozen_core, and for CASSCF task.active_space and method.multireference",
        "written_back": "only when it names matrix; scalar is written as absent",
        "reported": format!("run.engine = {ENGINE}"),
        "plan": PLAN_GAP,
        "refused": "every task.prop but energy (derivative integrals come from the default kernel; the mix was not tested); engine.fock = df, named or resolved (no four-centre integral is evaluated); range-separated hybrids and functionals with nonlocal correlation; double hybrids; a correlated method on engine.fock = direct; every other method (NEVPT2, CASPT2, SCI, MC-PDFT, GW, RPA, the ECP and X2C methods among them); cells, solvent and embedding; engine.auxiliary, engine.cholesky_threshold, engine.exchange, engine.cosx, engine.screening, engine.coulomb, engine.certify, engine.workers; basis-set ladders and the contract",
        "not_default": true
    })
}
