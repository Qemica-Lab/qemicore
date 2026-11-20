//! Independent supplied-source/operator/control replay through full-width tables.
use super::{Candidate, Ctx, checked, encoding, execute, info, request};
use qemicore_common::units::Energy;
use qemicore_resource::budget::active_subspace::determinants::{
    Space,
    transformed::{
        comparison,
        factorized::{Active, df, uniform},
        projection,
    },
};

#[test]
fn every_threshold_replays_literal_core_ion_sources_and_native_controls() {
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
        let corrected = encoding::corrected_one_body(&target.one_body, &target.two_body).unwrap();
        for bits in [1, 8, 64] {
            widths(&mut spec, bits);
            let r = execute(&ctx, &spec).unwrap();
            checked(&r);
            assert_eq!(info(&r).reference_factors, factors.len());
            for c in &info(&r).candidates {
                let spectra =
                    encoding::DoubleFactorized::from_vectors(&ctx, &factors, c.threshold_ha)
                        .unwrap();
                let offset = encoding::energy_offsets(
                    &ctx,
                    &corrected,
                    &factors,
                    spectra.summary(),
                    Energy::hartree(ao.ion_repulsion()),
                    Energy::hartree(target.core_energy),
                )
                .unwrap()[1]
                    .total;
                assert_eq!(c.restored_total_ha.to_bits(), offset.to_bits());
                let Some(op) = &c.operator else {
                    assert_eq!(spectra.summary().rank, 0);
                    continue;
                };
                let e = df::run(
                    &ctx,
                    Active {
                        one_body: &target.one_body,
                        factors: &factors,
                        scalar_ha: target.core_energy,
                    },
                    &corrected,
                    offset,
                    ao.ion_repulsion(),
                    df::Settings {
                        threshold: c.threshold_ha,
                        coefficient_bits: bits,
                        rotation_bits: bits.max(3),
                    },
                )
                .unwrap();
                assert_eq!(op.lambda_ha.to_bits(), e.lambda_ha().to_bits());
                assert_eq!(
                    op.components_ha.map(f64::to_bits),
                    [
                        e.scalar_upper_ha(),
                        e.one_body_upper_ha(),
                        e.two_body_upper_ha()
                    ]
                    .map(f64::to_bits)
                );
                assert_eq!(
                    op.operator_norm_upper_ha.to_bits(),
                    e.operator_norm_upper_ha().to_bits()
                );
                preparation(&ctx, &corrected, spectra.summary(), c);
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
        .df_allocation
        .as_mut()
        .unwrap();
    s.min_bits = Some(bits);
    s.max_bits = Some(bits);
    s.min_rotation_bits = Some(bits.max(3));
    s.max_rotation_bits = Some(bits.max(3));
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
    spectra: &encoding::DoubleFactors,
    c: &Candidate,
) {
    let p = c.preparation.as_ref().unwrap();
    let [root, conditional] = c.preparation_bits.unwrap();
    let a = encoding::uniform_encoding::double(
        ctx,
        corrected,
        spectra,
        c.coefficient_bits,
        encoding::uniform_encoding::AngleBits { root, conditional },
    )
    .unwrap();
    let controls: Vec<_> = a
        .preparation
        .branches
        .iter()
        .map(|b| uniform::Control::from_prepared(&b.preparation))
        .collect();
    let e = uniform::run_nested(
        ctx,
        a.coefficients.lambda.as_hartree(),
        uniform::Control::from_prepared(&a.preparation.root),
        &a.coefficients.root,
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
    assert_eq!(p.denominator, a.coefficients.root.denominator().to_string());
    assert_eq!(
        p.branches
            .iter()
            .map(|b| b.count.clone())
            .collect::<Vec<_>>(),
        a.coefficients
            .root
            .counts()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    );
    register(&p.root, e.root());
    assert_eq!(p.branches.len(), e.branches().len());
    for ((b, n), label) in p
        .branches
        .iter()
        .zip(e.branches())
        .zip(&a.coefficients.root_labels)
    {
        assert_eq!(b.label, *label);
        register(&b.preparation, n.preparation);
        assert_eq!(
            b.probability.map(f64::to_bits),
            n.probability.map(f64::to_bits)
        );
        assert_eq!(b.operator_upper.to_bits(), n.operator_upper.to_bits());
        assert_eq!(b.weighted_upper_ha.to_bits(), n.weighted_upper_ha.to_bits());
    }
}
fn register(r: &qemicore_common::schema::uniform_bound::Register, e: uniform::Prepared) {
    let c = e.control();
    assert_eq!(
        (r.valid_states, r.index_bits, r.angle_bits),
        (c.valid_states, c.index_bits, c.angle_bits)
    );
    assert_eq!(r.numerator, c.numerator.map(|n| n.to_string()));
    assert_eq!(r.failure.map(f64::to_bits), e.failure().map(f64::to_bits));
    assert_eq!(r.success.map(f64::to_bits), e.success().map(f64::to_bits));
}
