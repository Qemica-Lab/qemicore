//! Replay charge fits from the independently reconstructed retained SCF density.
use super::{BasisSet, Ctx, JobSpec, Matrix};
use qemicore_common::schema::result::{Properties, RespResult, RespStage};
use qemicore_mol::{
    Molecule,
    topology::{Bond, Topology},
};
use qemicore_props::esp::{Scheme, esp, resp};

fn same(a: &[f64], b: &[f64]) {
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

pub(super) fn verify(
    ctx: &Ctx,
    spec: &JobSpec,
    props: &Properties,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) {
    let Some(name) = spec.task.charges.as_deref() else {
        assert!(props.esp.is_none() && props.resp.is_none());
        return;
    };
    if name != "resp-two-stage" {
        let native = esp(ctx, mol, basis, density, Scheme::parse(name).unwrap()).unwrap();
        let v = props.esp.as_ref().unwrap();
        assert!(props.resp.is_none());
        assert_eq!(v.scheme, native.scheme.name());
        assert_eq!(v.points, native.points);
        same(&v.charges, &native.charges);
        same(&v.dipole_au, &native.dipole_au);
        same(
            &[v.rms, v.relative_rms, v.conditioning],
            &[native.rms, native.relative_rms, native.conditioning],
        );
        return;
    }
    let settings = if let Some(s) = &spec.task.resp {
        resp::Settings {
            stage_one_equivalences: s.stage_one_equivalences.clone(),
            stage_two_free: s.stage_two_free.clone(),
            stage_two_equivalences: s.stage_two_equivalences.clone(),
        }
    } else {
        let s = spec.task.resp_topology.as_ref().unwrap();
        let bonds = s
            .bonds
            .iter()
            .map(|v| Bond {
                atoms: [v[0], v[1]],
                order: u8::try_from(v[2]).unwrap(),
            })
            .collect::<Vec<_>>();
        let graph = Topology::new(mol, &bonds, &s.formal_charges, &s.isotopes).unwrap();
        resp::assign_topology(ctx, mol, &graph, s.max_search_nodes.unwrap())
            .unwrap()
            .settings
    };
    let native = resp::fit_resp(ctx, mol, basis, density, &settings).unwrap();
    let Some(RespResult::Computed { data }) = &props.resp else {
        panic!("computed retained RESP")
    };
    assert!(props.esp.is_none());
    assert_eq!(data.density, "scf-spin-summed");
    assert_eq!(data.points, native.points);
    assert_eq!(data.stage_two_skipped, native.stage_two_skipped);
    assert!(data.ensemble.is_none());
    same(&data.dipole_au, &native.dipole_au);
    stage(&data.stage_one, &native.stage_one, resp::STAGE_ONE_STRENGTH);
    stage(&data.stage_two, &native.stage_two, resp::STAGE_TWO_STRENGTH);
}

pub(super) fn stage(a: &RespStage, b: &resp::Stage, strength: f64) {
    same(&a.charges, &b.charges);
    assert_eq!(a.iterations, b.iterations);
    assert_eq!(
        a.conditioning.map(f64::to_bits),
        b.conditioning.map(f64::to_bits)
    );
    same(
        &[
            a.rms,
            a.relative_rms,
            a.stationarity,
            a.charge_residual,
            a.width,
            a.strength,
        ],
        &[
            b.rms,
            b.relative_rms,
            b.stationarity,
            b.charge_residual,
            resp::WIDTH,
            strength,
        ],
    );
}
