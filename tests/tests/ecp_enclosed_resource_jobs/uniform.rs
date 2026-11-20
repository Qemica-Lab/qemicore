//! Exact flagged controls, cost consistency and original paired-source replay.
#[path = "uniform/safety.rs"]
mod safety;
use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, plan_with_ctx};
use qemicore_common::schema::{
    error_term::{ConfidenceBasis, TermKind},
    job::EncodingSpec,
    result::EncodingInfo,
    uniform_bound,
    uniform_preparation::Spec,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{residual, uniform as native},
    encoding::{
        DoubleFactorization, Inputs, SingleFactorization, alias, uniform as point, uniform_cost,
        uniform_encoding::AngleBits,
    },
};

fn request(family: &str, selection: &str, angles: bool) -> JobSpec {
    let mut s = job(family, selection);
    s.task.encoding = Some(EncodingSpec {
        df_rotation_precision: angles.then_some(true),
        uniform_preparation: Some(Spec {
            root_bits: 8,
            conditional_bits: 8,
        }),
        ..Default::default()
    });
    s
}

fn checked_cost(row: &EncodingInfo, n: usize, precision: f64, controls: Spec) {
    let inputs = Inputs {
        spin_orbitals: 2 * n,
        lambda: row.lambda,
        precision,
        coefficient_bits: row.coefficient_bits.unwrap(),
    };
    let widths = AngleBits {
        root: controls.root_bits,
        conditional: controls.conditional_bits,
    };
    let cost = if row.encoding == "single-factorization" {
        uniform_cost::single(SingleFactorization { rank: row.rank }, &inputs, widths).unwrap()
    } else {
        uniform_cost::double(
            DoubleFactorization {
                rank: row.rank,
                eigenvectors: row.eigenvectors.unwrap(),
                rotation_bits: row.rotation_bits.unwrap(),
            },
            &inputs,
            widths,
        )
        .unwrap()
    };
    assert_eq!(
        (
            row.toffolis,
            row.toffolis_per_step,
            row.steps,
            row.logical_qubits
        ),
        (
            cost.toffolis,
            cost.toffolis_per_step,
            cost.steps,
            cost.logical_qubits
        )
    );
    assert!(row.factory.is_some());
}

fn checked(r: &CalcResult, angles: bool) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let plan = r.ecp.as_ref().unwrap().plan.resource.as_ref().unwrap();
    assert_eq!(
        plan.convention,
        "native-paired-restricted-enclosed-uniform-resource/1"
    );
    let controls = plan.uniform_preparation.unwrap();
    let resource = r.resource.as_ref().unwrap();
    assert!(!resource.precision_is_dominant);
    for row in &resource.encodings {
        let p = row.uniform_preparation.as_ref().unwrap();
        assert_eq!(
            (p.root_bits, p.conditional_bits),
            (controls.root_bits, controls.conditional_bits)
        );
        assert_eq!(p.cost_method, uniform_cost::METHOD);
        checked_cost(row, resource.orbitals, plan.precision, controls);
        let Some(i) = &p.enclosure else {
            assert!(!angles);
            assert_eq!(row.encoding, "double-factorization");
            assert!(row.df_operator_bound.is_none());
            continue;
        };
        assert_eq!(i.method, uniform_bound::METHOD);
        assert_eq!(i.model, uniform_bound::MODEL);
        assert_eq!(i.native_method, native::METHOD);
        assert_eq!(i.orbitals, resource.orbitals);
        assert_eq!(i.lambda_ha.to_bits(), row.lambda.to_bits());
        assert_eq!(
            i.restored_total_ha.to_bits(),
            row.energy_offset.as_ref().unwrap().total.to_bits()
        );
        let (method, minus, plus) = if let Some(b) = &row.sf_operator_bound {
            (&b.method, b.combined_minus_ha, b.combined_plus_ha)
        } else {
            let b = row.df_operator_bound.as_ref().unwrap();
            (&b.method, b.combined_minus_ha, b.combined_plus_ha)
        };
        assert_eq!(&i.base_method, method);
        assert_eq!(
            [i.combined_minus_ha, i.combined_plus_ha].map(f64::to_bits),
            residual::compose_correction(i.operator_norm_upper_ha, minus, plus)
                .unwrap()
                .map(f64::to_bits)
        );
        let b = row.budget.as_ref().unwrap();
        assert_eq!(
            b.terms
                .iter()
                .filter(|t| t.kind == TermKind::Numeric)
                .count(),
            2
        );
        for kind in [TermKind::Factorization, TermKind::ActiveSpace] {
            assert_eq!(b.terms.iter().filter(|t| t.kind == kind).count(), 1);
        }
        let terms: Vec<_> = b
            .terms
            .iter()
            .filter(|t| {
                t.source
                    .as_deref()
                    .is_some_and(|s| s.starts_with(uniform_bound::METHOD))
            })
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
        assert_eq!(
            [terms[0].minus, terms[0].plus].map(f64::to_bits),
            [i.operator_norm_upper_ha.to_bits(); 2]
        );
        assert!(!b.terms.iter().any(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("SF/DF uniform preparation:"))
        }));
    }
    let md = qemicore_common::report::markdown::render(r).unwrap();
    assert!(md.contains("Descriptive legacy uniform diagnostic only"));
    assert!(md.contains("Outward-composed AO/active/encoding/uniform correction"));
}

fn same_source(a: &CalcResult, b: &CalcResult) {
    let mut actual = a.ecp.as_ref().unwrap().resource.clone().unwrap();
    let baseline = b.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    // The outer frame hash binds the full request identity, not just orbitals.
    // The selected-frame and bare source/target/factor hashes below must agree.
    assert_ne!(actual.frame_hash, baseline.frame_hash);
    assert_eq!(actual.frame_hash.len(), 64);
    actual.frame_hash.clone_from(&baseline.frame_hash);
    let active = actual.active.as_mut().unwrap();
    assert!(
        active
            .model
            .contains("exact-control flagged uniform preparation")
    );
    assert_ne!(active.model, baseline.active.as_ref().unwrap().model);
    active
        .model
        .clone_from(&baseline.active.as_ref().unwrap().model);
    assert_eq!(&actual, baseline);
}

#[test]
fn all_selectors_families_and_angle_modes_preserve_preparation_base() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            for angles in [false, true] {
                let spec = request(family, selection, angles);
                let ctx = Ctx::new();
                let result = execute(&ctx, &spec).unwrap();
                checked(&result, angles);
                let mut baseline = spec.clone();
                baseline.task.encoding.as_mut().unwrap().uniform_preparation = None;
                let baseline = execute(&ctx, &baseline).unwrap();
                assert_eq!(result.energy, baseline.energy);
                assert_eq!(result.diag, baseline.diag);
                assert_eq!(
                    result.ecp.as_ref().unwrap().ks,
                    baseline.ecp.as_ref().unwrap().ks
                );
                same_source(&result, &baseline);
                let a = result.resource.as_ref().unwrap();
                let b = baseline.resource.as_ref().unwrap();
                assert_eq!(a.active_space, b.active_space);
                assert_eq!(
                    a.budget.as_ref().unwrap().terms,
                    b.budget.as_ref().unwrap().terms
                );
                for (a, b) in a.encodings.iter().zip(&b.encodings) {
                    assert_eq!(a.sf_operator_bound, b.sf_operator_bound);
                    assert_eq!(a.df_operator_bound, b.df_operator_bound);
                    assert_eq!(a.energy_offset, b.energy_offset);
                    assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
                    assert_eq!(a.coefficient_precision, b.coefficient_precision);
                    assert_eq!(a.df_coefficient_precision, b.df_coefficient_precision);
                    assert_eq!(a.df_rotation_precision, b.df_rotation_precision);
                }
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

fn original_registers(row: &EncodingInfo, n: usize) -> (Vec<f64>, Vec<usize>, Vec<usize>) {
    if let Some(sf) = &row.coefficient_precision {
        (
            sf.branches
                .iter()
                .map(|b| b.original_weight)
                .collect::<Vec<_>>(),
            (0..sf.branches.len()).collect::<Vec<_>>(),
            vec![n * (n + 1) / 2; sf.branches.len()],
        )
    } else {
        let df = row.df_coefficient_precision.as_ref().unwrap();
        (
            df.root_labels
                .iter()
                .map(|&k| df.branches[k].original_weight)
                .collect(),
            df.root_labels.clone(),
            df.root_labels
                .iter()
                .map(|&k| df.conditional_eigenvalues[k])
                .collect(),
        )
    }
}

fn replay(ctx: &Ctx, row: &EncodingInfo, n: usize) {
    let p = row.uniform_preparation.as_ref().unwrap();
    let i = p.enclosure.as_ref().unwrap();
    let (weights, labels, counts) = original_registers(row, n);
    let bits = |n: usize| usize::BITS - (n - 1).leading_zeros();
    let table = alias::build(ctx, &weights, row.coefficient_bits.unwrap()).unwrap();
    let root = point::prepare(ctx, weights.len() as u64, bits(weights.len()), p.root_bits).unwrap();
    let conditional: Vec<_> = counts
        .iter()
        .map(|&count| {
            let index = if row.encoding == "single-factorization" {
                2 * bits(n)
            } else {
                bits(count)
            };
            native::Control::from_prepared(
                &point::prepare(ctx, count as u64, index, p.conditional_bits).unwrap(),
            )
        })
        .collect();
    let native = native::run_nested(
        ctx,
        row.lambda,
        native::Control::from_prepared(&root),
        &table,
        &conditional,
    )
    .unwrap();
    assert_eq!(i.denominator, table.denominator().to_string());
    assert_eq!(
        [
            i.operator_norm_upper_ha,
            i.root_upper_ha,
            i.conditional_upper_ha
        ]
        .map(f64::to_bits),
        [
            native.operator_norm_upper_ha(),
            native.root_upper_ha(),
            native.conditional_upper_ha()
        ]
        .map(f64::to_bits)
    );
    assert_eq!(
        i.root.failure.map(f64::to_bits),
        native.root().failure().map(f64::to_bits)
    );
    assert_eq!(
        i.root.success.map(f64::to_bits),
        native.root().success().map(f64::to_bits)
    );
    assert_eq!(
        i.root.numerator,
        native.root().control().numerator.map(|v| v.to_string())
    );
    for (k, b) in i.branches.iter().enumerate() {
        let actual = &native.branches()[k];
        assert_eq!(b.label, labels[k]);
        assert_eq!(b.count, table.counts()[k].to_string());
        assert_eq!(
            b.probability.map(f64::to_bits),
            actual.probability.map(f64::to_bits)
        );
        assert_eq!(
            b.preparation.failure.map(f64::to_bits),
            actual.preparation.failure().map(f64::to_bits)
        );
        assert_eq!(
            b.preparation.success.map(f64::to_bits),
            actual.preparation.success().map(f64::to_bits)
        );
        assert_eq!(
            b.preparation.numerator,
            actual
                .preparation
                .control()
                .numerator
                .map(|v| v.to_string())
        );
        assert_eq!(b.operator_upper.to_bits(), actual.operator_upper.to_bits());
        assert_eq!(
            b.weighted_upper_ha.to_bits(),
            actual.weighted_upper_ha.to_bits()
        );
    }
}

#[test]
fn native_exact_alias_controls_and_costs_match_core_and_ion_models_through_64_bits() {
    for core in [false, true] {
        let mut spec = request("ECP-RHF", "window", true);
        spec.task.active_space.as_mut().unwrap().orbitals = 2;
        if core {
            spec.mol.geom = "Cl 0 0 0".into();
            spec.mol.charge = 3;
        } else {
            spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
            spec.mol.charge = 0;
            spec.method.basis = "LANL2DZ+6-31G".into();
        }
        for (cb, root, conditional) in [(1, 3, 64), (10, 8, 3), (64, 64, 64)] {
            let e = spec.task.encoding.as_mut().unwrap();
            e.coefficient_bits = Some(cb);
            e.rotation_bits = Some(root);
            e.uniform_preparation = Some(Spec {
                root_bits: root,
                conditional_bits: conditional,
            });
            let ctx = Ctx::new();
            let result = execute(&ctx, &spec).unwrap();
            checked(&result, true);
            for row in &result.resource.as_ref().unwrap().encodings {
                let offset = row.energy_offset.as_ref().unwrap();
                if core {
                    assert!(offset.core_energy.abs() > 1.);
                } else {
                    assert!(offset.nuclear_repulsion > 0.5);
                }
                replay(&ctx, row, 2);
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn uniform_canonical_identity_limits_and_non_enclosed_refusals() {
    let spec = request("ECP-RHF", "window", true);
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        canonical,
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap()
    );
    let mut absent = spec.clone();
    absent.task.encoding.as_mut().unwrap().uniform_preparation = None;
    assert_ne!(
        canonical.method.ecp,
        canonical_spec(&absent).unwrap().method.ecp
    );
    let mut stale = canonical.clone();
    stale.task.encoding.as_mut().unwrap().uniform_preparation = None;
    assert!(canonical_spec(&stale).is_err());
    for width in [0, 2, 65] {
        for root in [false, true] {
            let mut bad = spec.clone();
            let p = bad
                .task
                .encoding
                .as_mut()
                .unwrap()
                .uniform_preparation
                .as_mut()
                .unwrap();
            if root {
                p.root_bits = width;
            } else {
                p.conditional_bits = width;
            }
            assert!(canonical_spec(&bad).is_err());
        }
    }
    for diagnostic in [None, Some("nevpt2".into())] {
        let mut bad = spec.clone();
        bad.task.encoding.as_mut().unwrap().df_rotation_precision = None;
        let a = bad.task.active_space.as_mut().unwrap();
        a.diagnostic = diagnostic;
        a.construction = None;
        assert!(canonical_spec(&bad).is_err());
    }
    let mut full = spec.clone();
    full.task.active_space = None;
    assert!(canonical_spec(&full).is_err());
    assert!(
        plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes
            > plan_with_ctx(&Ctx::new(), &absent)
                .unwrap()
                .memory
                .required_bytes
    );
}

#[test]
fn uniform_maximum_active_frame_and_worker_identity() {
    let mut spec = request("ECP-RHF", "window", true);
    spec.task.active_space.as_mut().unwrap().orbitals = 8;
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    checked(&result, true);
    let active = result
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap();
    assert_eq!(active.restriction_loss_upper_ha.abs().to_bits(), 0);
    for workers in [1, 2, 8] {
        let repeated = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| execute(&ctx, &spec).unwrap());
        assert_eq!(result.resource, repeated.resource);
        assert_eq!(result.ecp, repeated.ecp);
    }
    assert_eq!(ctx.memory().used(), 0);
}
