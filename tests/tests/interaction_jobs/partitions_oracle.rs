//! Replay native partitions from independently reconstructed provider densities.
use super::{BasisSet, Ctx, JobSpec, Matrix};
use qemicore_common::schema::{
    bader::BaderResult,
    bader_convergence::BaderConvergenceInfo,
    result::{BeckeResult, Properties},
};
use qemicore_mol::Molecule;
use qemicore_workflow::{bader, becke};

pub(super) fn verify(
    ctx: &Ctx,
    spec: &JobSpec,
    props: &Properties,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
) {
    assert!(props.esp.is_none() && props.resp.is_none());
    if matches!(spec.task.charges.as_deref(), Some("hirshfeld" | "cm5")) {
        stockholder(
            ctx,
            props,
            mol,
            basis,
            density,
            spec.task.charges.as_deref().unwrap(),
        );
    } else if spec.task.charges.as_deref() == Some("hirshfeld-i") {
        ionic(ctx, spec, props, mol, basis, density);
    } else if spec.task.charges.as_deref() == Some("becke") {
        let g = spec.task.charge_grid.as_ref().unwrap();
        let grid = qemicore_dft::grid::GridSettings {
            radial: g.radial.unwrap() as usize,
            angular_degree: g.angular_degree.unwrap(),
            prune: g.prune.unwrap(),
        };
        let expected = becke::charges(ctx, mol, basis, density, spins, grid).unwrap();
        let Some(BeckeResult::Computed { data }) = &props.becke else {
            panic!("computed Becke");
        };
        assert_eq!(data, &expected);
        assert!(props.bader.is_none());
    } else {
        let initial = spec.task.bader.unwrap();
        let expected = if let Some(c) = spec.task.bader_convergence {
            let mut analysis = bader::convergence::analyze(
                ctx,
                mol,
                basis,
                density,
                spins,
                bader::convergence::Settings {
                    initial,
                    population_tolerance: c.population_tolerance,
                    count_tolerance: c.count_tolerance,
                    expansion_cells: c.expansion_cells,
                    max_rounds: c.max_rounds,
                    consecutive_rounds: c.consecutive_rounds,
                },
            )
            .unwrap();
            analysis.data.convergence = Some(BaderConvergenceInfo {
                method: analysis.method.into(),
                settings: c.into(),
                stop: analysis.stop,
                history: analysis.history,
            });
            analysis.data
        } else {
            bader::charges(ctx, mol, basis, density, spins, initial).unwrap()
        };
        let Some(BaderResult::Computed { data }) = &props.bader else {
            panic!("computed Bader");
        };
        assert_eq!(data.as_ref(), &expected);
        assert!(props.becke.is_none());
    }
}

fn ionic(
    ctx: &Ctx,
    spec: &JobSpec,
    props: &Properties,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) {
    // The molecular density is independently reconstructed from the retained
    // interaction. Replay the existing native ionic producer, not the adapter.
    let g = spec.task.charge_grid.as_ref().unwrap();
    let expected = qemicore_workflow::hirshfeld_i::charges(
        ctx,
        mol,
        basis,
        density,
        qemicore_dft::grid::GridSettings {
            radial: g.radial.unwrap() as usize,
            angular_degree: g.angular_degree.unwrap(),
            prune: g.prune.unwrap(),
        },
        spec.task.hirshfeld_i.unwrap(),
    )
    .unwrap();
    let Some(qemicore_common::schema::hirshfeld_i::HirshfeldIResult::Computed { data }) =
        &props.hirshfeld_i
    else {
        panic!("computed ionic stockholder");
    };
    assert_eq!(
        serde_json::to_vec(data).unwrap(),
        serde_json::to_vec(&expected).unwrap()
    );
    assert!(props.hirshfeld.is_none() && props.becke.is_none() && props.bader.is_none());
}

fn stockholder(
    ctx: &Ctx,
    props: &Properties,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    scheme: &str,
) {
    // Replay the original engine-selectable producer, not the new adapter,
    // on independently reconstructed retained-provider molecular density.
    let expected = qemicore_workflow::hirshfeld::charges(
        ctx,
        &qemicore_ints::MdEngine,
        mol,
        basis,
        density,
        qemicore_dft::grid::GridSettings::default(),
        scheme == "cm5",
    )
    .unwrap();
    let actual = props.hirshfeld.as_ref().expect("neutral Hirshfeld");
    assert_eq!(actual.scheme, scheme);
    assert!(props.becke.is_none() && props.bader.is_none());
    assert_eq!(
        actual
            .cm5
            .as_ref()
            .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
        expected
            .cm5
            .as_ref()
            .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
    );
    assert_eq!(
        actual
            .charges
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected
            .charges
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(actual.electrons.to_bits(), expected.electrons.to_bits());
    assert_eq!(
        actual.promolecule_electrons.to_bits(),
        expected.promolecule_electrons.to_bits()
    );
    assert_eq!(actual.points, expected.points);
}
