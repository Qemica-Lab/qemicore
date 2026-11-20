//! Actual retained AO reconstruction and selected-frame source binding.
use super::{Ctx, Frame, Input, Matrix, Model, Result, active, invalid};
use qemicore_corr::active::{ActiveSpace, factorized::Hamiltonian};
use qemicore_ints::{Screening, backend::native::mcmurchie_davidson::canonical_eri};
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space, transformed::factorized as native,
};

pub(super) struct SourceFrame {
    coefficients: Matrix<f64>,
    factors: Vec<Matrix<f64>>,
    space: ActiveSpace,
    provider: &'static str,
}

fn masks(space: &ActiveSpace, n: usize) -> Result<Space> {
    let mask = |indices: &[usize]| {
        if n > 8 || indices.iter().any(|&i| i >= n) || indices.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid(
                "enclosed retained selection needs ascending unique indices within eight full orbitals",
            ));
        }
        Ok(indices.iter().fold(0, |a, &i| a | (1 << i)))
    };
    Ok(Space {
        core: mask(&space.core)?,
        active: mask(&space.active)?,
    })
}

pub(super) fn workspace(
    n: usize,
    provider: &qemicore_common::schema::interaction::InteractionSpec,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
) -> Result<u64> {
    if !resolved.active_space.as_ref().is_some_and(|a| a.enclosed) {
        return Ok(0);
    }
    // Surrogate settings retain the provider's Cholesky threshold. This prices
    // worst-case source/actual ranks, every admissible selection and replay owners.
    let native = crate::resource_active_bound::workspace_bytes(resolved, mol, n)?;
    let basis = qemicore_basis::BasisSet::build(
        &crate::settings::largest_rung(&resolved.spec.method.basis),
        mol,
    )?;
    let encoding = encoding_workspace(n, provider, resolved)?;
    native
        .checked_add(canonical_eri::workspace_bytes(&Ctx::new(), &basis)?)
        .and_then(|v| v.checked_add(encoding))
        .ok_or_else(|| invalid("retained enclosure workspace overflow"))
}

fn encoding_workspace(
    ao: usize,
    provider: &qemicore_common::schema::interaction::InteractionSpec,
    resolved: &crate::settings::Resolved,
) -> Result<u64> {
    let controls = resolved
        .encoding
        .as_ref()
        .ok_or_else(|| invalid("missing encoding controls"))?;
    let n = resolved
        .active_space
        .as_ref()
        .filter(|a| a.orbitals > 0)
        .map_or(ao, |a| a.orbitals)
        .clamp(2, 8);
    // Retained factors are not active-space recompressed: m*m is not their cap.
    let rank = ao * ao;
    let mut bytes = native::sf::workspace_bytes(n, rank)?;
    if controls.df_rotation_precision {
        bytes += native::df::workspace_bytes(n, rank)?;
    }
    if controls.uniform_preparation.is_some() {
        bytes += crate::resource_uniform::enclosure::workspace_bytes(rank)?;
    }
    if controls.thc_rotation_precision
        && let Some(leaves) = crate::resource_thc::precision::retained_rank(provider)
    {
        bytes += native::thc::workspace_bytes(n, leaves.max(n), rank)?;
        if controls.thc_preparation_bits.is_some() {
            bytes += crate::resource_thc::preparation::enclosure::workspace_bytes()?;
        }
        if let Some(s) = controls.thc_allocation {
            bytes += crate::resource_thc::allocation::enclosed::workspace(
                n,
                rank,
                leaves.max(n),
                s,
                qemicore_resource::thc::Settings::default(),
            )?;
            bytes += crate::resource_thc::preparation::enclosure::workspace_bytes()?;
        }
    }
    Ok(bytes)
}

pub(super) fn bind_rows(
    ctx: &Ctx,
    target: &active::Target,
    factors: &[Matrix<f64>],
    corrected: &Matrix<f64>,
    rows: &mut [qemicore_common::schema::result::EncodingInfo],
    controls: &crate::settings::EncodingSettings,
    allocation: Option<&qemicore_common::schema::df_allocation::enclosed::Info>,
) -> Result<()> {
    let Some(bound) = target.info.as_ref().and_then(|a| a.bound.as_ref()) else {
        return Ok(());
    };
    stage(ctx, "retained_encoding_bind")?;
    for row in rows.iter_mut() {
        match row.encoding.as_str() {
            "single-factorization" => {
                crate::resource_precision::enclosure::attach(
                    ctx,
                    row,
                    &target.one_body,
                    corrected,
                    factors,
                    bound,
                )?;
                crate::resource_allocation::enclosed::uniform::bind(
                    ctx,
                    row,
                    target.one_body.rows(),
                )?;
            }
            "double-factorization" if controls.df_rotation_precision => {
                crate::resource_precision::df_enclosure::attach(
                    ctx,
                    row,
                    (&target.one_body, corrected, factors),
                    bound,
                    crate::resource_df_allocation::enclosed::selected(allocation)
                        .map_or(0., |c| c.threshold_ha),
                )?;
            }
            _ => {}
        }
        if let Some(prepared) = controls.uniform_preparation
            && (row.sf_operator_bound.is_some() || row.df_operator_bound.is_some())
        {
            crate::resource_uniform::enclosure::attach(ctx, row, target.one_body.rows(), prepared)?;
        }
    }
    crate::resource_df_allocation::enclosed::bind(ctx, rows, allocation, target.one_body.rows())?;
    stage(ctx, "retained_encoding_publish")
}

pub(super) fn prepare(
    ctx: &Ctx,
    provider: Model<'_, '_>,
    frame: &Frame,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<(Hamiltonian, SourceFrame)> {
    stage(ctx, "retained_enclosure_construct")?;
    let selection = masks(space, coefficients.cols())?;
    if provider.factor_count() > native::MAX_FACTORS {
        return Err(invalid("too many retained AO factors for enclosure"));
    }
    let mut factors = Vec::with_capacity(provider.factor_count());
    for i in 0..provider.factor_count() {
        stage(ctx, "retained_enclosure_source_factor")?;
        factors.push(provider.reconstruct(ctx, i)?);
    }
    let source = native::Source {
        one_body: &frame.core,
        factors: &factors,
        coefficients,
    };
    let p = native::project(ctx, source, selection)?;
    let kind = match provider {
        Model::Spectral(_) => "spectral",
        Model::Thc(_) => "thc",
        Model::SelectedThc { .. } => "selected-thc",
    };
    Ok((
        Hamiltonian {
            one_body: p.one_body,
            vectors: p.factors,
            core_energy: p.core_energy,
        },
        SourceFrame {
            coefficients: coefficients.clone(),
            factors,
            space: space.clone(),
            provider: kind,
        },
    ))
}

pub(super) fn bind(
    ctx: &Ctx,
    input: &Input<'_>,
    frame: &Frame,
    target: &mut active::Target,
    actual_factors: &[Matrix<f64>],
) -> Result<()> {
    let Some(source) = &target.enclosed else {
        return Ok(());
    };
    stage(ctx, "retained_enclosure_compare")?;
    let n = source.coefficients.cols();
    let space = masks(&source.space, n)?;
    let occupied = input.mol.occupation()?.alpha;
    let sector = Sector {
        alpha: occupied,
        beta: occupied,
    };
    let plan = native::work_plan(
        frame.core.rows(),
        n,
        source.factors.len(),
        actual_factors.len(),
        sector,
        space,
    )?;
    let _trial_storage = ctx.reserve_memory(8 * plan.selected_dimension as u64)?;
    let mut trial = vec![0.; plan.selected_dimension];
    trial[0] = 1.;
    let evidence = canonical_eri::run(ctx, &input.basis, Screening { threshold: 0. }, |eri| {
        native::retained::run_with(
            ctx,
            native::Source {
                one_body: &frame.core,
                factors: &source.factors,
                coefficients: &source.coefficients,
            },
            sector,
            space,
            &trial,
            native::Active {
                one_body: &target.one_body,
                factors: actual_factors,
                scalar_ha: target.core_energy,
            },
            |index| eri.get(index),
        )
    })?;
    let report = crate::resource_active_bound::retained::report(
        &evidence,
        &source.space,
        &source.coefficients,
        source.provider,
    )?;
    stage(ctx, "retained_enclosure_publish")?;
    target
        .info
        .as_mut()
        .ok_or_else(|| invalid("missing retained active selection"))?
        .bound = Some(report);
    Ok(())
}

fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}
