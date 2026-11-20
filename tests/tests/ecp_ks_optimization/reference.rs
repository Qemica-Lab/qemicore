use super::*;
use qemicore_dft::{
    ecp::{Spin, gradient},
    functional::{
        Functional,
        mixture::Mixture,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::{Point, io};

pub(super) fn geometry(job: &JobSpec, points: &[[f64; 3]]) -> String {
    let mol = io::parse(&job.mol.geom, io::Format::Xyz, job.mol.charge, job.mol.mult).unwrap();
    mol.atoms
        .iter()
        .zip(points)
        .map(|(a, p)| {
            format!(
                "{} {:.17} {:.17} {:.17}",
                qemicore_mol::element::symbol(a.z).unwrap(),
                qemicore_common::units::Length::bohr(p[0]).as_angstrom(),
                qemicore_common::units::Length::bohr(p[1]).as_angstrom(),
                qemicore_common::units::Length::bohr(p[2]).as_angstrom()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn matches(
    job: &JobSpec,
    row: &qemicore_common::schema::ecp::EcpEvaluation,
    result: Option<&CalcResult>,
) {
    let ctx = Ctx::new();
    let mut mol = io::parse(&job.mol.geom, io::Format::Xyz, job.mol.charge, job.mol.mult).unwrap();
    for (a, p) in mol.atoms.iter_mut().zip(&row.geometry) {
        a.position = Point::bohr(p[0], p[1], p[2]);
    }
    let pair = qemicore_basis::ecp_library::build(&ctx, &job.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let functional: Box<dyn Functional> = if let Some(xc) = &job.method.xc {
        let terms: Vec<_> = xc.terms.iter().map(|(c, n)| (*c, n.as_str())).collect();
        Box::new(Mixture::new(&xc.label, xc.exact, &terms).unwrap())
    } else if job.method.functional == "PBE" {
        Box::new(Pbe)
    } else {
        Box::new(Pbe0)
    };
    let mut controls = gradient::Settings::default();
    controls.energy.model.envelope.exponent_ratio = 65536;
    controls.energy.model.envelope.scaled_displacement = 256;
    controls.energy.level_shift = job.engine.level_shift.unwrap_or(0.);
    let native = gradient::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        controls,
        if job.method.method == "ECP-RKS" {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        },
        functional,
        GridSettings::coarse(),
    )
    .unwrap();
    assert_eq!(
        row.energy.to_bits(),
        native.state.reference.energy_total().to_bits()
    );
    assert_eq!(row.gradient, native.state.gradient);
    if let Some(result) = result {
        let ks = result.ecp.as_ref().unwrap().ks.as_ref().unwrap();
        assert_eq!(ks.grid_points, native.points);
        assert_eq!(ks.xc_energy.to_bits(), native.xc_energy.to_bits());
        assert_eq!(
            ks.integrated_electrons.to_bits(),
            native.integrated_electrons.to_bits()
        );
        assert_eq!(
            result.diag.residual.to_bits(),
            native.state.reference.residual().to_bits()
        );
    }
    drop(native);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}
