//! Complete paired valence Hamiltonians through existing SF/DF resource models.
//!
//! Selected spaces are closed-shell restricted (every selector, with a
//! diagnostic) or an open-shell ECP-ROHF window (no diagnostic, named so).
mod active;
mod correction;
mod enclosed;
mod factories;
use super::{Input, config, invalid, ks, sites, solve};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        ecp::{EcpResource, EcpResourcePlan},
        job::{EncodingSpec, JobSpec},
        result::{CalcResult, ResourceInfo},
    },
};
use qemicore_corr::ao2mo::ecp;
use qemicore_ints::{cholesky, relativistic::ecp::LocalTerms};
use qemicore_resource::encoding::{self, PrecisionSettings};
use qemicore_scf::model::extended;
use qemicore_tensor::dense::Matrix;

pub(crate) const CONVENTION: &str = "native-paired-full-valence-resource/2";
pub(super) fn convention(spec: &JobSpec) -> &'static str {
    if crate::resource_active_bound::requested(spec) {
        if crate::resource_joint::requested(spec) {
            "native-paired-restricted-enclosed-joint-allocation/1"
        } else if enclosed::thc::allocation::requested(spec) {
            enclosed::thc::allocation::CONVENTION
        } else if enclosed::thc::requested(spec) {
            enclosed::thc::CONVENTION
        } else if enclosed::df_allocation::controls(spec).is_some() {
            enclosed::df_allocation::CONVENTION
        } else if enclosed::allocation::controls(spec).is_some() {
            enclosed::allocation::CONVENTION
        } else if enclosed::uniform::controls(spec).is_some() {
            enclosed::uniform::CONVENTION
        } else if enclosed::df::requested(spec) {
            enclosed::df::CONVENTION
        } else {
            enclosed::CONVENTION
        }
    } else if crate::resource_active_correction::requested(spec) {
        correction::CONVENTION
    } else if active::open(spec) {
        active::OPEN_CONVENTION
    } else if spec.task.active_space.is_some() {
        active::CONVENTION
    } else {
        CONVENTION
    }
}
pub(crate) const OMISSION: &str = "Full interacting valence Hamiltonian: no ECP transferability, basis, omitted-core/spin-orbit, state preparation or complete circuit/physical energy-error certificate; no precision-dominance claim. Integral transforms and residuals use ordinary f64, not outward-rounded enclosures. KS orbitals supply only a frame, not an XC quantum operator or the KS total energy.";

pub(super) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop.eq_ignore_ascii_case("resource")
}

/// What an open-shell ECP-ROHF window is, and everything it refuses.
pub(crate) fn open_shell_capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": ["ECP-ROHF"],
        "selections": ["window"],
        "convention": active::OPEN_CONVENTION,
        "frame": "the reference's own shared spatial orbitals, unrotated, in the job's engine.rohf_convention (roothaan or davidson)",
        "partition": "class membership by occupation: every singly occupied orbital active, the highest doubly occupied columns active as pairs, the remaining doubly occupied columns folded, the lowest virtual columns active; inside the doubly occupied and virtual classes the column order is the effective-Fock eigenvalue order of engine.rohf_convention",
        "convention_dependence": "the ROHF energy does not depend on engine.rohf_convention, but the orbitals inside the doubly occupied and virtual classes do: the encoded matrix elements and lambda are those of the chosen convention, and a window that splits either class can also fold and keep different subspaces, with a different folded core energy and in-sector spectrum (it does unless the split falls where neither convention mixes orbitals, as between symmetry blocks); a window that takes each of those two classes whole or not at all keeps both, though not lambda; the convention is part of the job identity",
        "electrons": "mol.mult - 1 unpaired electrons plus whole pairs, at most 64; 2..=32 active orbitals",
        "sector": "active alpha/beta counts of the reference determinant; the encoded operator is spin-free and fixes neither the sector nor total spin",
        "diagnostic": null,
        "diagnostic_omission": qemicore_resource::budget::ACTIVE_SPACE_OPEN_SHELL,
        "diagnostic_omission_when_nothing_is_outside": qemicore_resource::budget::ACTIVE_SPACE_OPEN_SHELL_COMPLETE,
        "budget": "no active_space term; the omission is named once in every budget and never written as zero",
        "report": ["resource.active_space.spin_electrons", "resource.active_space.correlation_outside_omitted"],
        "refused": ["natural", "entropy", "avas", "diagnostic=mp2", "diagnostic=nevpt2", "diagnostic=enclosed",
            "construction=enclosed-hermitian", "unrestricted references", "closed-shell references through ROHF"],
        "open": ["a correlation diagnostic of any kind", "a convention-invariant choice of the paired and virtual window orbitals"],
        "uncertainty_omission": active::OPEN_MODEL})
}

pub(super) fn allocation_payload(spec: &JobSpec) -> Result<u64> {
    let physical = factories::payload(spec)?;
    let allocation = enclosed::allocation::cache_payload(spec)?
        .checked_add(enclosed::df_allocation::cache_payload(spec)?)
        .ok_or_else(|| invalid("resource", "combined allocation payload overflow"))?;
    let bytes = allocation
        .checked_add(enclosed::thc::cache_payload(spec)?)
        .and_then(|v| v.checked_add(physical))
        .ok_or_else(|| invalid("resource", "combined witness payload overflow"))?;
    if crate::resource_joint::requested(spec) || factories::requested(spec) {
        // Include the existing 4 MiB base payload and final decision in the
        // joint ceiling. Independent requests retain their existing admission.
        bytes
            .checked_add(if crate::resource_joint::requested(spec) {
                4096
            } else {
                0
            })
            .filter(|b| *b <= (64 << 20) - (4 << 20))
            .ok_or_else(|| {
                invalid(
                    "task.encoding",
                    "summed paired histories and witnesses exceed the 64 MiB payload envelope",
                )
            })
    } else {
        Ok(bytes)
    }
}

pub(super) fn canonical(spec: &mut JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    active::canonical(spec)?;
    let mut e = spec.task.encoding.clone().unwrap_or_default();
    factories::canonical(&mut e)?;
    crate::resource_counts::refuse(&e, "paired ECP")?;
    if e.df_rotation_precision.is_some() && !crate::resource_active_bound::requested(spec) {
        return Err(invalid(
            "task.encoding.df_rotation_precision",
            "paired explicit angles require restricted enclosed active-space construction",
        ));
    }
    if let Some(controls) = e.uniform_preparation {
        if !crate::resource_active_bound::requested(spec) {
            return Err(invalid(
                "task.encoding.uniform_preparation",
                "paired preparation requires restricted enclosed active-space construction",
            ));
        }
        crate::resource_uniform::validate(controls)?;
    }
    let defaults = PrecisionSettings::default();
    let sf_allocation = enclosed::allocation::canonical(spec, &e)?;
    let df_allocation = enclosed::df_allocation::canonical(spec, &e)?;
    let thc = enclosed::thc::canonical(spec, &e)?;
    let thc_allocation = enclosed::thc::allocation::canonical(spec, &e)?;
    let joint_allocation = crate::resource_joint::validate(&e)?.then_some(true);
    let bits = PrecisionSettings {
        coefficient_bits: e.coefficient_bits.unwrap_or(defaults.coefficient_bits),
        rotation_bits: e.rotation_bits.unwrap_or(defaults.rotation_bits),
    };
    bits.validate()?;
    let precision = spec
        .task
        .precision
        .unwrap_or(crate::settings::DEFAULT_PRECISION);
    let threshold = spec.engine.cholesky_threshold.unwrap_or(1e-8);
    if !(1e-12..=1.).contains(&precision) || !(1e-12..=1e-2).contains(&threshold) {
        return Err(invalid(
            "resource",
            "precision must be in [1e-12,1] Ha and Cholesky threshold in [1e-12,1e-2]",
        ));
    }
    spec.task.precision = Some(precision);
    spec.engine.cholesky_threshold = Some(threshold);
    spec.task.encoding = Some(EncodingSpec {
        parallel_factory: e.parallel_factory,
        logical_counts: None,
        factory_optimization: e.factory_optimization,
        heterogeneous_optimization: e.heterogeneous_optimization,
        joint_allocation,
        coefficient_bits: Some(bits.coefficient_bits),
        rotation_bits: Some(bits.rotation_bits),
        df_rotation_precision: (e.df_rotation_precision == Some(true)).then_some(true),
        uniform_preparation: e.uniform_preparation,
        sf_allocation,
        df_allocation,
        thc,
        thc_allocation,
        thc_rotation_precision: (e.thc_rotation_precision == Some(true)
            || e.thc_preparation_bits.is_some()
            || thc_allocation.is_some())
        .then_some(true),
        thc_preparation_bits: e.thc_preparation_bits,
    });
    if joint_allocation.is_some() || factories::requested(spec) {
        allocation_payload(spec)?;
    }
    Ok(())
}

pub(super) fn plan(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
) -> Result<Option<EcpResourcePlan>> {
    if !requested(spec) {
        return Ok(None);
    }
    let n = pair.basis().n_functions();
    active::validate(spec, pair)?;
    if n < 2 {
        return Err(invalid(
            "resource",
            "SF/DF resources require at least two spatial orbitals",
        ));
    }
    let assembly = ecp::workspace_bytes(ctx, pair)?;
    let correction_work = correction::workspace_bytes(spec, pair)?;
    let enclosed_work = enclosed::workspace_bytes(ctx, spec, pair)?;
    let factories_work = factories::workspace(spec)?;
    // Maximum rank <= n^2; 64 dense n^4 double arrays conservatively cover
    // original/reconstructed/difference tensors, flat and matrix factors,
    // DF spectra/rotations and eigensolver temporaries. The additional 64 MiB
    // covers fixed cost/report/serialization objects; native precision kernels
    // retain their own source-owned quotes. Caller-held SCF/pair storage is extra.
    let precision_work = encoding::sf_precision::workspace_bytes(n, n * n)?
        .max(encoding::df_precision::workspace_bytes(n, n * n)?);
    let count = u64::try_from(n).map_err(|_| invalid("resource", "dimension overflow"))?;
    let bytes = assembly
        .checked_add(512 * count.pow(4))
        .and_then(|b| {
            b.checked_add(if spec.task.active_space.is_some() {
                128 * count.pow(4) + (32 << 20)
            } else {
                0
            })
        })
        .and_then(|b| b.checked_add(64 << 20))
        .and_then(|b| b.checked_add(precision_work))
        .and_then(|b| b.checked_add(correction_work))
        .and_then(|b| b.checked_add(enclosed_work))
        .and_then(|b| b.checked_add(factories_work))
        .and_then(|b| {
            b.checked_add(if crate::resource_joint::requested(spec) {
                4096
            } else {
                0
            })
        })
        .ok_or_else(|| invalid("resource", "workspace overflow"))?;
    let bits = spec.task.encoding.as_ref().expect("canonical widths");
    Ok(Some(EcpResourcePlan {
        parallel_factory: bits.parallel_factory,
        factory_optimization: bits.factory_optimization,
        heterogeneous_optimization: bits.heterogeneous_optimization,
        joint_allocation: bits.joint_allocation,
        thc_allocation: bits.thc_allocation,
        thc: bits.thc,
        thc_rotation_precision: bits.thc_rotation_precision,
        thc_preparation_bits: bits.thc_preparation_bits,
        df_allocation: enclosed::df_allocation::controls(spec).cloned(),
        sf_allocation: enclosed::allocation::controls(spec),
        uniform_preparation: enclosed::uniform::controls(spec),
        df_rotation_precision: enclosed::df::requested(spec).then_some(true),
        active_space: spec.task.active_space.clone(),
        convention: convention(spec).into(),
        frame: if ["ECP-UHF", "ECP-UKS"].contains(&spec.method.method.as_str()) {
            "complete alpha spatial frame for both spins"
        } else {
            "complete shared spatial frame for both spins"
        }
        .into(),
        precision: spec.task.precision.unwrap(),
        threshold: spec.engine.cholesky_threshold.unwrap(),
        coefficient_bits: bits.coefficient_bits.unwrap(),
        rotation_bits: bits.rotation_bits.unwrap(),
        workspace_bytes: bytes,
    }))
}

pub(super) fn run(ctx: &Ctx, spec: &JobSpec, input: &Input, result: &mut CalcResult) -> Result<()> {
    let mut staged = result.clone();
    let pair = &input.pair;
    let (mol, basis) = (pair.molecule(), pair.basis());
    let sites = sites(pair);
    if ks::requested(spec) {
        let (_, functional) = ks::functional(spec)?;
        let state = qemicore_dft::ecp::run(
            ctx,
            mol,
            basis,
            &sites,
            ks::settings(spec),
            ks::spin(spec),
            functional,
            ks::grid(spec)?,
        )?;
        solve::record_ks(&input.identity, &mut staged, &state)?;
        record(
            ctx,
            spec,
            input,
            &mut staged,
            &state.state.model().hamiltonian,
            &state.state.alpha().coefficients,
            &state.state.alpha().orbital_energies,
        )?;
    } else {
        let settings = config::settings(spec);
        match spec.method.method.as_str() {
            "ECP-RHF" => {
                let state = extended::run_rhf(ctx, mol, basis, &sites, settings)?.result;
                solve::record_rhf(&input.identity, &mut staged, &state)?;
                record(
                    ctx,
                    spec,
                    input,
                    &mut staged,
                    &state.model.hamiltonian,
                    &state.scf.coefficients,
                    &state.scf.orbital_energies,
                )?;
            }
            "ECP-UHF" => {
                let state = extended::run_uhf(ctx, mol, basis, &sites, settings)?.result;
                solve::record_uhf(&input.identity, &mut staged, &state)?;
                record(
                    ctx,
                    spec,
                    input,
                    &mut staged,
                    &state.model().hamiltonian,
                    &state.alpha().coefficients,
                    &state.alpha().orbital_energies,
                )?;
            }
            _ => {
                let state =
                    extended::run_rohf(ctx, mol, basis, &sites, settings, config::rohf(spec))?
                        .result;
                solve::record_rohf(&input.identity, &mut staged, &state)?;
                record(
                    ctx,
                    spec,
                    input,
                    &mut staged,
                    &state.model().hamiltonian,
                    state.coefficients(),
                    state.effective_orbital_energies(),
                )?;
            }
        }
        solve::warnings(&mut staged);
    }
    crate::resource_joint::finish(ctx, spec, &mut staged)?;
    factories::finish(ctx, spec, &mut staged)?;
    ctx.check_cancelled()?;
    *result = staged;
    Ok(())
}

fn record(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &Input,
    result: &mut CalcResult,
    model: &LocalTerms,
    c: &Matrix<f64>,
    energies: &[f64],
) -> Result<()> {
    let plan = input.identity.resource.as_ref().expect("resource plan");
    let work = ctx.reserve_memory(plan.workspace_bytes)?;
    let stage = ctx.stage("ecp/resource");
    ctx.check_cancelled()?;
    let h = ecp::assemble(&work, &input.pair, model, c)?;
    let selected = active::prepare(&work, spec, &input.pair, &h, model, c, energies)?;
    let (one, two, core) = selected
        .as_ref()
        .map_or((h.one_body(), h.two_body(), 0.), |s| {
            (&s.one, s.two.as_slice(), s.info.core_energy)
        });
    let n = one.rows();
    let factors = cholesky::decompose(&work, two, n, plan.threshold)?;
    let (vectors, symmetry_change) = hermitian_factors(ctx, &factors)?;
    let reconstructed = reconstruct(ctx, n, &vectors)?;
    let residual = two
        .iter()
        .zip(&reconstructed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let active_bound = selected.as_ref().and_then(|s| s.info.bound.as_ref());
    let factor_residual = active_bound
        .map(|a| enclosed::encoding::factor_residual(&work, two, &vectors, a))
        .transpose()?;
    let term = if let Some(info) = &factor_residual {
        enclosed::encoding::term(info)
    } else {
        qemicore_resource::budget::factorization(two, &reconstructed, n)?
    };
    let lambda = qemicore_resource::hamiltonian::lambda(one, two)?;
    let mut estimate = estimate(lambda, plan.precision, term, selected.as_ref())?;
    let omission = if selected.is_some() {
        active::model(spec)
    } else {
        OMISSION
    };
    estimate.budget.missing.push(omission);
    // An open-shell window's rows take every omission from the projection's
    // own list, and its resource-level budget names them once the rows are
    // built: no list of that document repeats an entry. Every other document
    // keeps the shape it has.
    let stated = selected
        .as_ref()
        .and_then(|s| s.info.correlation_outside_omitted.clone());
    if stated.is_none() {
        estimate.budget.budget.omitted.push(omission.into());
    }
    let corrected = encoding::corrected_one_body(one, two)?;
    let (encodings, df_allocation) = encodings(
        &work,
        &vectors,
        (one, &corrected, h.ion_repulsion(), core),
        plan,
        &estimate.budget,
        active_bound.zip(factor_residual.as_ref()),
    )?;
    if let Some(stated) = stated {
        estimate
            .budget
            .budget
            .omitted
            .extend([stated, omission.into()]);
    }
    let mut provenance = provenance(
        input,
        c,
        &h,
        &factors,
        &vectors,
        (residual, symmetry_change),
    )?;
    if let Some(s) = &selected {
        active::bind(&mut provenance, s, h.ion_repulsion())?;
    }
    provenance.active_factor_residual = factor_residual;
    let mut resource = report(estimate, encodings, selected.map(|s| s.info), omission);
    resource.df_enclosed_allocation = df_allocation;
    drop(stage);
    ctx.check_cancelled()?;
    result.ecp.as_mut().expect("recorded reference").resource = Some(provenance);
    result.resource = Some(resource);
    crate::resource_allocation::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
    crate::resource_df_allocation::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
    crate::resource_thc::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
    Ok(())
}

// The budget with its active-space part: the full space, a selection's
// diagnostic term, or for an open-shell window the named omission. That
// window has no diagnostic, so its budget is not assembled as a full space.
// The omission is in the projection's own list, which every encoding row
// copies; the caller adds it to the resource-level budget after the rows
// are built, so that no list names it twice.
fn estimate(
    lambda: qemicore_resource::Lambda,
    precision: f64,
    factorization: qemicore_common::schema::error_term::ErrorTerm,
    selected: Option<&active::Target>,
) -> Result<qemicore_resource::Estimate> {
    let Some(target) = selected.filter(|s| s.info.correlation_outside_omitted.is_some()) else {
        let active_term = selected
            .map(|s| crate::resource_active_correction::term(&s.info))
            .transpose()?;
        return qemicore_resource::estimate_with(
            lambda,
            precision,
            Some(factorization),
            active_term,
        );
    };
    qemicore_resource::estimate_stated(
        lambda,
        precision,
        Some(factorization),
        target.composition()?,
        qemicore_resource::budget::BasisComposition::Omitted(
            qemicore_resource::budget::BASIS_NOT_COMPOSED,
        ),
    )
}

fn encodings(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    operators: (&Matrix<f64>, &Matrix<f64>, f64, f64),
    plan: &EcpResourcePlan,
    projected: &qemicore_resource::budget::Projected,
    enclosed: Option<(
        &qemicore_common::schema::active_bound::ActiveBoundInfo,
        &qemicore_common::schema::ecp::factor::EcpFactorResidual,
    )>,
) -> Result<EncodingRows> {
    let bits = PrecisionSettings {
        coefficient_bits: plan.coefficient_bits,
        rotation_bits: plan.rotation_bits,
    };
    let mut encodings = crate::execute::sf_df_encoding_costs(
        ctx,
        vectors,
        operators,
        plan.threshold,
        plan.precision,
        bits,
        projected,
    )?;
    crate::resource_precision::attach(
        ctx,
        &mut encodings[0],
        operators.1,
        vectors,
        bits.coefficient_bits,
    )?;
    enclosed::uniform::prepare(ctx, &mut encodings, operators.0.rows(), plan)?;
    let mut df_allocation = None;
    if let Some((active, source)) = enclosed {
        if let Some(search) = &plan.df_allocation {
            df_allocation = Some(enclosed::df_allocation::apply(
                ctx,
                &mut encodings,
                &crate::resource_df_allocation::Request {
                    vectors,
                    operators,
                    bits,
                    projected,
                    search,
                },
                source,
            )?);
        }
        if let Some(search) = plan.sf_allocation {
            enclosed::allocation::apply(
                ctx,
                &mut encodings[0],
                &crate::resource_allocation::Request {
                    vectors,
                    operators,
                    threshold: plan.threshold,
                    bits,
                    projected,
                    search,
                },
                source,
            )?;
        }
        enclosed::encoding::attach_sf(
            ctx,
            &mut encodings[0],
            (operators.0, operators.1, vectors),
            active,
            source,
        )?;
        crate::resource_allocation::enclosed::uniform::bind(
            ctx,
            &mut encodings[0],
            operators.0.rows(),
        )?;
    }
    bind_df(
        ctx,
        &mut encodings,
        (operators.0, operators.1, vectors),
        plan,
        enclosed,
        df_allocation.as_ref(),
    )?;
    enclosed::uniform::attach(ctx, &mut encodings, operators.0.rows(), plan)?;
    enclosed::thc::append(
        ctx,
        &mut encodings,
        (vectors, operators),
        plan,
        projected,
        enclosed,
    )?;
    Ok((encodings, df_allocation))
}

fn bind_df(
    ctx: &Ctx,
    rows: &mut [qemicore_common::schema::result::EncodingInfo],
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    plan: &EcpResourcePlan,
    enclosed: Option<(
        &qemicore_common::schema::active_bound::ActiveBoundInfo,
        &qemicore_common::schema::ecp::factor::EcpFactorResidual,
    )>,
    allocation: Option<&qemicore_common::schema::df_allocation::enclosed::Info>,
) -> Result<()> {
    if plan.df_rotation_precision == Some(true) || plan.df_allocation.is_some() {
        let (active, source) = enclosed.ok_or_else(|| {
            invalid(
                "task.encoding.df_rotation_precision",
                "missing enclosed active/factor source",
            )
        })?;
        enclosed::df::attach(
            ctx,
            rows,
            inputs,
            active,
            source,
            crate::resource_df_allocation::enclosed::selected(allocation)
                .map_or(plan.threshold, |c| c.threshold_ha),
        )?;
    }
    crate::resource_df_allocation::enclosed::bind(ctx, rows, allocation, inputs.0.rows())
}

type EncodingRows = (
    Vec<qemicore_common::schema::result::EncodingInfo>,
    Option<qemicore_common::schema::df_allocation::enclosed::Info>,
);

fn report(
    estimate: qemicore_resource::Estimate,
    encodings: Vec<qemicore_common::schema::result::EncodingInfo>,
    active_space: Option<qemicore_common::schema::result::ActiveSpaceInfo>,
    omission: &str,
) -> ResourceInfo {
    let lambda = estimate.lambda;
    let physical = estimate.physical(
        &qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        crate::execute::DEFAULT_TARGET_FAILURE,
    );
    let mut omitted: Vec<String> = estimate
        .budget
        .missing
        .iter()
        .map(|s| (*s).into())
        .collect();
    omitted.push(encoding::FINITE_PRECISION_OMISSION.into());
    ResourceInfo {
        symmetry_shift: None,
        joint_allocation: None,
        df_allocation: None,
        df_enclosed_allocation: None,
        sparsity: None,
        spectral: None,
        orbitals: lambda.orbitals,
        system_qubits: estimate.system_qubits,
        lambda: lambda.total(),
        lambda_one_body: lambda.one_body,
        lambda_two_body: lambda.two_body,
        precision: estimate.precision,
        queries: estimate.queries,
        code_distance: physical.distance,
        physical_qubits: physical.data_qubits,
        seconds: physical.seconds,
        model: format!("{}\n{}\n{omission}", estimate.model, physical.model),
        budget_omits: omitted,
        precision_is_dominant: false,
        encodings,
        active_space,
        budget: Some(estimate.budget.budget),
        // One basis: `estimate_with` names the basis term as not composed.
        basis: None,
        force_cost: None,
        layout: None,
        refinement: None,
    }
}

fn reconstruct(ctx: &Ctx, n: usize, vectors: &[Matrix<f64>]) -> Result<Vec<f64>> {
    let mut reconstructed = Vec::with_capacity(n.pow(4));
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    reconstructed.push(vectors.iter().map(|v| v.get(p, q) * v.get(r, s)).sum());
                }
            }
        }
    }
    Ok(reconstructed)
}

fn provenance(
    input: &Input,
    c: &Matrix<f64>,
    h: &ecp::Hamiltonian,
    factors: &cholesky::Cholesky,
    vectors: &[Matrix<f64>],
    changes: (f64, f64),
) -> Result<EcpResource> {
    let plan = input.identity.resource.as_ref().expect("resource plan");
    Ok(EcpResource {
        active_factor_residual: None,
        active: None,
        frame_hash: content_hash(
            &(&input.identity, c.rows(), c.cols(), c.as_slice()),
            "ecp-resource-frame/1",
        )?
        .to_string(),
        operator_hash: content_hash(
            &(
                h.one_body().as_slice(),
                h.two_body(),
                h.ion_repulsion(),
                h.occupation().alpha,
                h.occupation().beta,
            ),
            CONVENTION,
        )?
        .to_string(),
        raw_factors_hash: content_hash(
            &(factors.nbf, plan.threshold, &factors.vectors),
            "ecp-resource-factors/1",
        )?
        .to_string(),
        factors_hash: content_hash(
            &(
                factors.nbf,
                plan.threshold,
                vectors.iter().map(Matrix::as_slice).collect::<Vec<_>>(),
            ),
            "ecp-resource-hermitian-factors/1",
        )?
        .to_string(),
        factor_symmetry_change: changes.1,
        ion_repulsion_hartree: h.ion_repulsion(),
        metric_residual: h.metric_residual(),
        rank: factors.rank,
        reconstruction_residual: changes.0,
    })
}

// MO contraction roundoff can leave antisymmetric components in a Cholesky
// factor. Quantum square-factor consumers require a Hermitian one-body matrix.
// Use its explicitly recorded Hermitian part, never relax the eigensolver.
// The caller reconstructs THESE vectors for the original-minus-encoded budget.
fn hermitian_factors(ctx: &Ctx, factors: &cholesky::Cholesky) -> Result<(Vec<Matrix<f64>>, f64)> {
    let n = factors.nbf;
    let mut vectors = Vec::with_capacity(factors.rank);
    let mut change = 0.0_f64;
    for values in factors.vectors.chunks_exact(n * n) {
        ctx.check_cancelled()?;
        let mut v = Matrix::from_col_major(n, n, values.to_vec())?;
        if !v.all_finite() || !v.is_symmetric(1e-9) {
            return Err(invalid(
                "resource.factors",
                "native MO factors must be finite and symmetric within the existing 1e-9 admission gate",
            ));
        }
        for p in 0..n {
            for q in 0..p {
                let (a, b) = (v.get(p, q), v.get(q, p));
                let value = 0.5 * a + 0.5 * b;
                change = change.max((value - a).abs()).max((value - b).abs());
                v.set(p, q, value);
                v.set(q, p, value);
            }
        }
        vectors.push(v);
    }
    Ok((vectors, change))
}
