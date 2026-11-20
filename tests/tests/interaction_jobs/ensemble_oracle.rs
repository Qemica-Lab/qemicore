//! Independent native provider/SCF reconstruction, followed by a joint fit.
use super::*;
use qemicore_common::{
    hash::content_hash,
    schema::result::{RespBlock, RespResult},
};
use qemicore_props::esp::resp::{self, ensemble};

pub(in super::super) fn block(result: &CalcResult) -> &RespBlock {
    let Some(RespResult::Computed { data }) = result.props.as_ref().and_then(|p| p.resp.as_ref())
    else {
        panic!("computed ensemble required: {:?}", result.factorization);
    };
    data
}

// Keep the independent provider -> SCF -> joint-fit oracle visible in one place.
#[allow(clippy::too_many_lines)]
pub(in super::super) fn verify(spec: &JobSpec, result: &CalcResult) {
    let ctx = Ctx::new();
    let canonical = qemicore_workflow::settings::canonical_spec(spec).unwrap();
    let data = result.props.as_ref().unwrap().resp.as_ref().unwrap();
    let block = match data {
        RespResult::Computed { data } => data.ensemble.as_ref().unwrap(),
        RespResult::ComputedMapped { data } => &data.ensemble,
        RespResult::Unavailable { error } => panic!("{error}"),
    };
    let provenance = block.retained.as_ref().unwrap();
    assert_eq!(provenance.convention, "retained-full-scf-resp-ensemble/1");
    assert_eq!(provenance.references.len(), block.conformers.len());
    let mut molecules = Vec::new();
    let mut bases = Vec::new();
    let mut densities = Vec::new();
    for (i, record) in provenance.references.iter().enumerate() {
        assert!(
            record.source.family.is_none()
                && record.source.properties.is_none()
                && record.source.resource.is_none()
        );
        let mut single = canonical.clone();
        if i > 0 {
            let c = &canonical.task.resp_ensemble.as_ref().unwrap().conformers[i - 1];
            single.mol.geom.clone_from(&c.geom);
            single.mol.format.clone_from(&c.format);
        }
        single.task = qemicore_common::schema::job::TaskSpec::default();
        single.engine.interaction = Some(record.source.request.clone());
        let (single, resolved, mol) = reference_input(&single);
        let basis = BasisSet::build(&single.method.basis, &mol).unwrap();
        let source = source_factors(&ctx, &basis, &record.source.request);
        let one = |op| {
            MdEngine
                .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
                .unwrap()
        };
        let overlap = one(OneElectronOperator::Overlap);
        let core = one(OneElectronOperator::Kinetic)
            .axpy(1., &one(OneElectronOperator::NuclearAttraction))
            .unwrap();
        let mut density = None;
        let mut calculate = |provider: &dyn TwoElectron<Value = f64>, bytes| {
            let s = resolved.scf;
            let settings = fb::Settings {
                convergence: s.convergence,
                max_iterations: s.max_iterations,
                linear_dependency_threshold: s.linear_dependency_threshold,
                diis_space: s.diis_space,
                level_shift: Energy::hartree(s.level_shift),
                second_order: s.second_order,
                stability: s.stability,
                provider_workspace_bytes: bytes,
            };
            let h = fb::Hamiltonian {
                overlap: &overlap,
                core: &core,
                interaction: provider,
                constant: Energy::hartree(mol.nuclear_repulsion().unwrap()),
            };
            let occ = mol.occupation().unwrap();
            let (p, spins, kind, energy, iterations, residual) = if single.method.method == "ROHF" {
                let convention = if single.engine.rohf_convention.as_deref() == Some("davidson") {
                    Convention::Davidson
                } else {
                    Convention::Roothaan
                };
                let r = fb::run_rohf(&ctx, h, occ, settings, convention, None).unwrap();
                (
                    r.density_alpha.axpy(1., &r.density_beta).unwrap(),
                    Some((r.density_alpha, r.density_beta)),
                    "rohf",
                    r.energy_total,
                    r.iterations,
                    r.residual,
                )
            } else if single.method.method == "UHF" || mol.multiplicity != 1 {
                let r = fb::run_uhf(&ctx, h, occ, settings, None).unwrap();
                (
                    r.alpha.density.axpy(1., &r.beta.density).unwrap(),
                    Some((r.alpha.density, r.beta.density)),
                    "unrestricted",
                    r.energy_total,
                    r.iterations,
                    r.residual,
                )
            } else {
                let r = fb::run_rhf(&ctx, h, occ.alpha, settings, None).unwrap();
                (
                    r.density,
                    None,
                    "restricted",
                    r.energy_total,
                    r.iterations,
                    r.residual,
                )
            };
            assert_eq!(record.reference, kind);
            assert_eq!(
                record.density_hash,
                content_hash(
                    &(
                        overlap.rows(),
                        overlap.as_slice(),
                        p.as_slice(),
                        spins.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())),
                        kind
                    ),
                    "retained-full-scf-reference-properties/2"
                )
                .unwrap()
                .to_string()
            );
            if let Some(s) = &block.conformers[i].scf {
                assert_eq!(s.energy_hartree.to_bits(), energy.to_bits());
                assert_eq!(s.iterations, iterations);
                assert_eq!(s.residual.to_bits(), residual.to_bits());
            } else {
                assert_eq!(i, 0);
            }
            density = Some(p);
        };
        if record.source.convention == "native-canonical-family-interaction/1" {
            let q = qemicore_tensor::linalg::sqrt_inv_sym(
                &ctx,
                &overlap,
                resolved.scf.linear_dependency_threshold,
            )
            .unwrap();
            let map = overlap.matmul(&q).unwrap().transpose();
            let factors = source
                .iter()
                .map(|v| qemicore_corr::ao2mo::one_electron(v, &q).unwrap())
                .collect::<Vec<_>>();
            match &record.source.request {
                InteractionSpec::Spectral {
                    spectral_threshold, ..
                } => {
                    let fit = DoubleFactorized::from_vectors(&ctx, &factors, *spectral_threshold)
                        .unwrap();
                    let ao = fit.transform(&ctx, &map).unwrap();
                    calculate(&ao, ao.mean_field_workspace_bytes().unwrap());
                }
                _ => with_provider(&ctx, &factors, &record.source.request, |_, _, _, thc| {
                    let ao = thc.unwrap().fit.transform(&ctx, &map).unwrap();
                    calculate(&ao, ao.mean_field_workspace_bytes().unwrap());
                }),
            }
        } else if record.source.selection.is_some() {
            let mut reference = Box::new(result.clone());
            reference.factorization.as_mut().unwrap().interaction = Some((*record.source).clone());
            rank_oracle::with_provider(
                &ctx,
                &source,
                (&overlap, resolved.scf.linear_dependency_threshold),
                &record.source.request,
                &reference,
                |p, _, b, _| calculate(p, b),
            );
        } else {
            with_provider(&ctx, &source, &record.source.request, |p, _, b, _| {
                calculate(p, b);
            });
        }
        densities.push(density.unwrap());
        molecules.push(mol);
        bases.push(basis);
    }
    let refs = molecules
        .iter()
        .zip(&bases)
        .zip(&densities)
        .zip(&block.input.weights)
        .map(
            |(((molecule, basis), density), &weight)| ensemble::Density {
                molecule,
                basis,
                density,
                weight,
            },
        )
        .collect::<Vec<_>>();
    let conformers = match data {
        RespResult::Computed { data } => {
            let s = &data.settings;
            let settings = resp::Settings {
                stage_one_equivalences: s.stage_one_equivalences.clone(),
                stage_two_free: s.stage_two_free.clone(),
                stage_two_equivalences: s.stage_two_equivalences.clone(),
            };
            let native = ensemble::fit_densities(&ctx, &refs, &settings).unwrap();
            charges_oracle::stage(&data.stage_one, &native.stage_one, resp::STAGE_ONE_STRENGTH);
            charges_oracle::stage(&data.stage_two, &native.stage_two, resp::STAGE_TWO_STRENGTH);
            native.conformers
        }
        RespResult::ComputedMapped { data } => {
            let s = &data.settings;
            let site = |s: &qemicore_common::schema::job::RespSite| ensemble::mapped::Site {
                conformer: s.conformer,
                atom: s.atom,
            };
            let settings = ensemble::mapped::Settings {
                stage_one_equivalences: s
                    .stage_one_equivalences
                    .iter()
                    .map(|g| g.iter().map(site).collect())
                    .collect(),
                stage_two_free: s.stage_two_free.iter().map(site).collect(),
                stage_two_equivalences: s
                    .stage_two_equivalences
                    .iter()
                    .map(|g| g.iter().map(site).collect())
                    .collect(),
            };
            let native = ensemble::mapped::fit_densities(&ctx, &refs, &settings).unwrap();
            assert_eq!(data.stage_one.charges, native.stage_one.charges);
            assert_eq!(data.stage_two.charges, native.stage_two.charges);
            assert_eq!(data.stage_two.rms.to_bits(), native.stage_two.rms.to_bits());
            assert_eq!(
                data.stage_two.constraint_rank,
                native.stage_two.constraint_rank
            );
            native.conformers
        }
        RespResult::Unavailable { error } => panic!("{error}"),
    };
    for (actual, expected) in block.conformers.iter().zip(&conformers) {
        assert_eq!(actual.points, expected.points);
        assert_eq!(
            actual.stage_two_rms.to_bits(),
            expected.stage_two.rms.to_bits()
        );
        assert_eq!(
            actual.dipole_au.map(f64::to_bits),
            expected.dipole_au.map(f64::to_bits)
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}
