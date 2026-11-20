//! Literal paired operator and full-factor replay of every retained prefix.
use super::{Ctx, checked, encoding, execute, info, request};
use qemicore_common::units::Energy;
use qemicore_resource::budget::active_subspace::determinants::{
    Space,
    transformed::{
        comparison,
        factorized::{Active, sf, uniform as native},
        projection,
    },
};

#[test]
fn every_prefix_replays_original_core_and_ion_sources_and_native_preparation() {
    for core in [false, true] {
        let mut spec = request("ECP-RHF", "window", true, 1000.);
        spec.task.active_space.as_mut().unwrap().orbitals = 2;
        if core {
            spec.mol.geom = "Cl 0 0 0".into();
            spec.mol.charge = 3;
        } else {
            spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
            spec.mol.charge = 0;
            spec.method.basis = "LANL2DZ+6-31G".into();
        }
        let ctx = Ctx::new();
        let (pair, state) = super::super::native(&ctx, &spec);
        let ao =
            super::super::ecp::source::assemble(&ctx, &pair, &state.model.hamiltonian).unwrap();
        let space = if core {
            Space {
                core: 1,
                active: 0b110,
            }
        } else {
            Space {
                core: 0,
                active: 0b11,
            }
        };
        let target = projection::run(
            &ctx,
            comparison::Source {
                one_body: ao.one_body(),
                two_body: ao.two_body(),
                coefficients: &state.scf.coefficients,
            },
            space,
        )
        .unwrap();
        let threshold = 1e-8;
        let factors = super::super::encoding::factors(&ctx, &target.two_body, 2, threshold);
        let corrected = encoding::corrected_one_body(&target.one_body, &target.two_body).unwrap();
        for bits in [1, 8, 64] {
            widths(&mut spec, bits);
            let result = execute(&ctx, &spec).unwrap();
            checked(&result);
            assert_eq!(info(&result).reference_factors, factors.len());
            for c in &info(&result).candidates {
                let prefix = &factors[..c.rank];
                let errors = qemicore_resource::budget::encoding_errors(
                    &ctx,
                    &target.one_body,
                    &corrected,
                    prefix,
                    threshold,
                )
                .unwrap();
                let offsets = encoding::energy_offsets(
                    &ctx,
                    &corrected,
                    prefix,
                    &errors.double,
                    Energy::hartree(ao.ion_repulsion()),
                    Energy::hartree(target.core_energy),
                )
                .unwrap();
                let e = sf::run_prefix(
                    &ctx,
                    Active {
                        one_body: &target.one_body,
                        factors: &factors,
                        scalar_ha: target.core_energy,
                    },
                    &corrected,
                    c.rank,
                    offsets[0].total,
                    ao.ion_repulsion(),
                    bits,
                )
                .unwrap();
                assert_eq!(c.restored_total_ha.to_bits(), offsets[0].total.to_bits());
                assert_eq!(c.lambda_ha.to_bits(), e.lambda_ha().to_bits());
                assert_eq!(
                    c.components_ha.map(f64::to_bits),
                    [
                        e.scalar_upper_ha(),
                        e.one_body_upper_ha(),
                        e.two_body_upper_ha()
                    ]
                    .map(f64::to_bits)
                );
                assert_eq!(
                    c.operator_norm_upper_ha.to_bits(),
                    e.operator_norm_upper_ha().to_bits()
                );
                preparation(&ctx, &corrected, prefix, c);
            }
        }
        drop(ao);
        drop(state);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn widths(spec: &mut super::JobSpec, bits: u32) {
    let s = spec
        .task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap();
    s.min_bits = Some(bits);
    s.max_bits = Some(bits);
    s.uniform_preparation = Some(qemicore_common::schema::uniform_preparation::Window {
        min_root_bits: bits.max(3),
        max_root_bits: bits.max(3),
        min_conditional_bits: bits.max(3),
        max_conditional_bits: bits.max(3),
    });
}

fn preparation(
    ctx: &Ctx,
    corrected: &qemicore_tensor::dense::Matrix<f64>,
    factors: &[qemicore_tensor::dense::Matrix<f64>],
    c: &super::Candidate,
) {
    let p = c.uniform_preparation.as_ref().unwrap();
    let native = encoding::uniform_encoding::single(
        ctx,
        corrected,
        factors,
        c.coefficient_bits,
        encoding::uniform_encoding::AngleBits {
            root: p.root.angle_bits,
            conditional: p.conditional.angle_bits,
        },
    )
    .unwrap();
    let controls: Vec<_> = native
        .preparation
        .branches
        .iter()
        .map(|b| native::Control::from_prepared(&b.preparation))
        .collect();
    let e = native::run_nested(
        ctx,
        native.coefficients.lambda.as_hartree(),
        native::Control::from_prepared(&native.preparation.root),
        &native.coefficients.root,
        &controls,
    )
    .unwrap();
    assert_eq!(
        [
            p.operator_norm_upper_ha,
            p.root_upper_ha,
            p.conditional_upper_ha
        ]
        .map(f64::to_bits),
        [
            e.operator_norm_upper_ha(),
            e.root_upper_ha(),
            e.conditional_upper_ha()
        ]
        .map(f64::to_bits)
    );
    assert_eq!(
        p.root.numerator,
        e.root().control().numerator.map(|v| v.to_string())
    );
    assert_eq!(
        p.root.failure.map(f64::to_bits),
        e.root().failure().map(f64::to_bits)
    );
    for b in e.branches() {
        assert_eq!(
            p.conditional.numerator,
            b.preparation.control().numerator.map(|v| v.to_string())
        );
        assert_eq!(
            p.conditional.failure.map(f64::to_bits),
            b.preparation.failure().map(f64::to_bits)
        );
    }
}
