//! Literal AO/core/ion source and independently fitted per-rank candidate replay.
use super::{Ctx, checked, execute, info, request};
use qemicore_resource::{
    budget::active_subspace::determinants::{
        Space,
        transformed::{
            comparison,
            factorized::{self, Active},
            projection,
        },
    },
    encoding::{self, PrecisionSettings},
    thc,
};

#[test]
fn paired_thc_allocation_replays_every_rank_from_literal_sources_and_64_bit_controls() {
    for core in [false, true] {
        let mut s = request("ECP-RHF", "window", 2, true, 1000.);
        s.task.active_space.as_mut().unwrap().orbitals = 2;
        if core {
            s.mol.geom = "Cl 0 0 0".into();
            s.mol.charge = 3;
        } else {
            s.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
            s.mol.charge = 0;
            s.method.basis = "LANL2DZ+6-31G".into();
        }
        let ctx = Ctx::new();
        let (pair, state) = super::super::native(&ctx, &s);
        let ao =
            super::super::ecp::source::assemble(&ctx, &pair, &state.model.hamiltonian).unwrap();
        let p = projection::run(
            &ctx,
            comparison::Source {
                one_body: ao.one_body(),
                two_body: ao.two_body(),
                coefficients: &state.scf.coefficients,
            },
            if core {
                Space {
                    core: 1,
                    active: 0b110,
                }
            } else {
                Space {
                    core: 0,
                    active: 0b11,
                }
            },
        )
        .unwrap();
        let factors = super::super::encoding::factors(&ctx, &p.two_body, 2, 1e-8);
        for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
            for bits in [1, 8, 64] {
                let e = s.task.encoding.as_mut().unwrap();
                e.thc.as_mut().unwrap().objective = Some(match objective {
                    thc::Objective::Factors => qemicore_common::schema::job::ThcObjective::Factors,
                    thc::Objective::Integrals => {
                        qemicore_common::schema::job::ThcObjective::Integrals
                    }
                });
                let a = e.thc_allocation.as_mut().unwrap();
                a.coefficient_bits = [bits; 2];
                a.rotation_bits = [bits.max(3); 2];
                a.preparation_bits = [bits.max(3); 2];
                let r = execute(&ctx, &s).unwrap();
                checked(&r);
                for rank in &info(&r).ranks {
                    let initial = thc::pair_leaves(&ctx, 2, rank.rank).unwrap();
                    let fit = thc::fit_thc(
                        &ctx,
                        &factors,
                        &initial,
                        thc::Settings {
                            objective,
                            max_iterations: 2,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        rank.fit.as_ref().unwrap().replacement_bound_ha.to_bits(),
                        fit.replacement_error.magnitude().to_bits()
                    );
                    replay(
                        &ctx,
                        Active {
                            one_body: &p.one_body,
                            factors: &factors,
                            scalar_ha: p.core_energy,
                        },
                        &fit,
                        ao.ion_repulsion(),
                        rank,
                    );
                }
            }
        }
        drop(p);
        drop(ao);
        drop(state);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}
fn replay(
    ctx: &Ctx,
    source: Active<'_>,
    fit: &thc::Factorization<'_>,
    ion: f64,
    rank: &qemicore_common::schema::thc_allocation::enclosed::Rank,
) {
    for c in &rank.candidates {
        let a = encoding::thc::preparation::analyze(
            ctx,
            source.one_body,
            fit,
            f64::MAX,
            PrecisionSettings {
                coefficient_bits: c.bits[0],
                rotation_bits: c.bits[1],
            },
            c.bits[2],
        )
        .unwrap();
        let total =
            a.reference.coefficients.electronic_offset.as_hartree() + ion + source.scalar_ha;
        assert_eq!(rank.restored_total_ha.to_bits(), total.to_bits());
        let base = factorized::thc::run(
            ctx,
            source,
            fit,
            total,
            ion,
            factorized::thc::Settings {
                coefficient_bits: c.bits[0],
                rotation_bits: c.bits[1],
                qpe_precision_ha: f64::MAX,
            },
        )
        .unwrap();
        let p = factorized::thc::preparation::run(
            ctx,
            &base,
            factorized::uniform::Control::from_prepared(&a.preparation),
        )
        .unwrap();
        assert_eq!(
            c.base_components_ha.map(f64::to_bits),
            [
                base.scalar_upper_ha(),
                base.one_body_upper_ha(),
                base.two_body_upper_ha()
            ]
            .map(f64::to_bits)
        );
        assert_eq!(
            c.operator_norm_upper_ha.to_bits(),
            p.operator_norm_upper_ha().to_bits()
        );
        assert_eq!(
            c.register.failure.map(f64::to_bits),
            p.preparation().failure().map(f64::to_bits)
        );
        assert_eq!(
            c.register.success.map(f64::to_bits),
            p.preparation().success().map(f64::to_bits)
        );
    }
}
