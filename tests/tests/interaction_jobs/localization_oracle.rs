//! Replay the native producer from independently reconstructed retained orbitals.
use super::{CalcResult, Ctx, JobSpec, Matrix, MdEngine};

pub(super) fn verify(ctx: &Ctx, spec: &JobSpec, result: &CalcResult, coefficients: &Matrix<f64>) {
    let Some(scheme) = spec.task.localize.as_deref() else {
        return;
    };
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::classify(&spec.mol.geom).unwrap(),
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let basis = qemicore_basis::BasisSet::build(&spec.method.basis, &mol).unwrap();
    let native = qemicore_props::localize(
        ctx,
        &MdEngine,
        &mol,
        &basis,
        coefficients,
        mol.occupation().unwrap().alpha,
        qemicore_props::Scheme::parse(scheme).unwrap(),
    )
    .unwrap();
    let reported = result.props.as_ref().unwrap().localized.as_ref().unwrap();
    assert_eq!(reported.scheme, native.scheme.name());
    assert_eq!(reported.sweeps, native.sweeps);
    assert_eq!(
        reported.functional_before.to_bits(),
        native.functional_before.to_bits()
    );
    assert_eq!(
        reported.functional_after.to_bits(),
        native.functional_after.to_bits()
    );
    assert_eq!(reported.orbitals.len(), native.centroids.len());
    for (i, orbital) in reported.orbitals.iter().enumerate() {
        assert_eq!(
            orbital.centroid_bohr.map(f64::to_bits),
            native.centroids[i].map(f64::to_bits)
        );
        assert_eq!(orbital.spread_bohr2.to_bits(), native.spreads[i].to_bits());
        assert_eq!(
            orbital
                .populations
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            native.populations[i]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}
