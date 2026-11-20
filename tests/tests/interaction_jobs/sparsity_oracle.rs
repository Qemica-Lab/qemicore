//! Exact native replay plus independently enumerated dense coefficient statistics.
use super::{Ctx, Matrix, close};
use qemicore_common::schema::{result::ResourceInfo, sparsity::SparsityChannel};
use qemicore_resource::sparsity;

pub(super) fn verify(ctx: &Ctx, report: &ResourceInfo, h: &Matrix<f64>, g: &[Matrix<f64>]) {
    let Some(info) = &report.sparsity else {
        return;
    };
    let thresholds = info.settings.thresholds_ha.as_ref().unwrap();
    let native =
        sparsity::analyze_factors(ctx, h, g, thresholds, info.settings.max_entries.unwrap())
            .unwrap();
    assert_eq!(info.source, "factor-reconstructed-mo");
    assert_eq!(info.method, sparsity::METHOD);
    assert_eq!(info.orbitals, h.rows());
    let norm = qemicore_resource::hamiltonian::lambda_from_vectors_with_ctx(ctx, h, g).unwrap();
    assert_eq!(norm.one_body.to_bits(), report.lambda_one_body.to_bits());
    assert_eq!(norm.two_body.to_bits(), report.lambda_two_body.to_bits());
    let n = h.rows();
    let one: Vec<_> = (0..n)
        .flat_map(|p| (0..n).map(move |q| h.get(p, q)))
        .collect();
    let mut two = Vec::with_capacity(n.pow(4));
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let mut value = 0.0;
                    for factor in g {
                        let weight = factor.get(p, q);
                        if weight != 0.0 {
                            value += weight * factor.get(r, s);
                        }
                    }
                    two.push(value);
                }
            }
        }
    }
    channel(&info.one_body, &native.one_body, &one);
    channel(&info.two_body, &native.two_body, &two);
    for (i, value) in info.discarded_monomial_l1_ha.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            (2. * native.one_body.cuts[i].discarded_l1 + 2. * native.two_body.cuts[i].discarded_l1)
                .to_bits()
        );
    }
}

fn channel(actual: &SparsityChannel, native: &sparsity::Channel<f64>, values: &[f64]) {
    assert_eq!(actual.entries, values.len() as u64);
    assert_eq!(
        actual.nonzero,
        values.iter().filter(|v| **v != 0.0).count() as u64
    );
    assert_eq!(actual.entries, native.entries);
    assert_eq!(actual.nonzero, native.nonzero);
    assert_eq!(actual.l1_ha.to_bits(), native.l1.to_bits());
    assert_eq!(actual.maximum_ha.to_bits(), native.maximum_ha.to_bits());
    assert_eq!(actual.cuts.len(), native.cuts.len());
    for (cut, expected) in actual.cuts.iter().zip(&native.cuts) {
        let kept: Vec<_> = values
            .iter()
            .map(|v| v.abs())
            .filter(|v| *v != 0.0 && *v >= cut.threshold_ha)
            .collect();
        let discarded: Vec<_> = values
            .iter()
            .map(|v| v.abs())
            .filter(|v| *v != 0.0 && *v < cut.threshold_ha)
            .collect();
        assert_eq!(cut.kept, kept.len() as u64);
        assert_eq!(cut.discarded, discarded.len() as u64);
        assert_eq!(cut.kept, expected.kept);
        assert_eq!(cut.discarded, expected.discarded);
        assert_eq!(cut.kept_l1_ha.to_bits(), expected.kept_l1.to_bits());
        assert_eq!(
            cut.discarded_l1_ha.to_bits(),
            expected.discarded_l1.to_bits()
        );
        close(cut.kept_l1_ha, kept.iter().sum(), 1e-10);
        close(cut.discarded_l1_ha, discarded.iter().sum(), 1e-10);
    }
}
