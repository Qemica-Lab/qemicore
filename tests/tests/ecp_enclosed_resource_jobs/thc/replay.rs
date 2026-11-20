//! Literal paired AO/core/ion sources and independently rebuilt native THC fits.
use super::{Ctx, checked, execute, request, row};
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
fn paired_thc_replays_literal_sources_and_native_controls_through_64_bits() {
    for core in [false, true] {
        let mut s = request("ECP-RHF", "window", 2, 2);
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
        let target = projection::run(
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
        let factors = super::super::encoding::factors(&ctx, &target.two_body, 2, 1e-8);
        for objective in [thc::Objective::Factors, thc::Objective::Integrals] {
            let initial = thc::pair_leaves(&ctx, 2, 2).unwrap();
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
            for bits in [1, 8, 64] {
                let e = s.task.encoding.as_mut().unwrap();
                e.coefficient_bits = Some(bits);
                e.rotation_bits = Some(bits.max(3));
                e.thc_preparation_bits = Some(bits.max(3));
                e.thc.as_mut().unwrap().objective = Some(match objective {
                    thc::Objective::Factors => qemicore_common::schema::job::ThcObjective::Factors,
                    thc::Objective::Integrals => {
                        qemicore_common::schema::job::ThcObjective::Integrals
                    }
                });
                let r = execute(&ctx, &s).unwrap();
                checked(&r, 2);
                let row = row(&r);
                assert_eq!(row.thc_fit.as_ref().unwrap().loss_history, fit.loss_history);
                assert_eq!(
                    row.thc_fit.as_ref().unwrap().replacement_error,
                    fit.replacement_error
                );
                replay(
                    &ctx,
                    &r,
                    &fit,
                    Active {
                        one_body: &target.one_body,
                        factors: &factors,
                        scalar_ha: target.core_energy,
                    },
                    ao.ion_repulsion(),
                    bits,
                );
            }
        }
        drop(target);
        drop(ao);
        drop(state);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn replay(
    ctx: &Ctx,
    r: &super::CalcResult,
    fit: &thc::Factorization<'_>,
    active: Active<'_>,
    ion: f64,
    bits: u32,
) {
    let row = row(r);
    let precision = r.resource.as_ref().unwrap().precision;
    let a = encoding::thc::preparation::analyze(
        ctx,
        active.one_body,
        fit,
        precision,
        PrecisionSettings {
            coefficient_bits: bits,
            rotation_bits: bits.max(3),
        },
        bits.max(3),
    )
    .unwrap();
    let offset = a.reference.coefficients.electronic_offset.as_hartree() + ion + active.scalar_ha;
    assert_eq!(
        row.energy_offset.as_ref().unwrap().total.to_bits(),
        offset.to_bits()
    );
    assert_eq!(row.toffolis, a.cost.toffolis);
    assert_eq!(row.logical_qubits, a.cost.logical_qubits);
    let bound = factorized::thc::run(
        ctx,
        active,
        fit,
        offset,
        ion,
        factorized::thc::Settings {
            coefficient_bits: bits,
            rotation_bits: bits.max(3),
            qpe_precision_ha: precision,
        },
    )
    .unwrap();
    let actual = row.thc_operator_bound.as_ref().unwrap();
    let prepared = factorized::thc::preparation::run(
        ctx,
        &bound,
        factorized::uniform::Control::from_prepared(&a.preparation),
    )
    .unwrap();
    let p = row
        .thc_preparation
        .as_ref()
        .unwrap()
        .enclosure
        .as_ref()
        .unwrap();
    assert_eq!(p.base_method, actual.method);
    assert_eq!(
        p.failure_identity_ha.map(f64::to_bits),
        prepared.failure_identity_ha().map(f64::to_bits)
    );
    assert_eq!(
        p.preparation_upper_ha.to_bits(),
        prepared.preparation_upper_ha().to_bits()
    );
    assert_eq!(
        p.operator_norm_upper_ha.to_bits(),
        prepared.operator_norm_upper_ha().to_bits()
    );
    assert_eq!(
        p.register.failure.map(f64::to_bits),
        prepared.preparation().failure().map(f64::to_bits)
    );
    assert_eq!(
        p.register.success.map(f64::to_bits),
        prepared.preparation().success().map(f64::to_bits)
    );
    assert_eq!(
        [
            actual.scalar_upper_ha,
            actual.one_body_upper_ha,
            actual.two_body_upper_ha,
            actual.operator_norm_upper_ha
        ]
        .map(f64::to_bits),
        [
            bound.scalar_upper_ha(),
            bound.one_body_upper_ha(),
            bound.two_body_upper_ha(),
            bound.operator_norm_upper_ha()
        ]
        .map(f64::to_bits)
    );
}
