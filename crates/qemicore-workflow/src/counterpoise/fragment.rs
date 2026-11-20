use super::{BasisSet, Ctx, Molecule, Resolved, Result, invalid};
use qemicore_common::schema::counterpoise::FragmentEnergy;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_dft::contribution::XcContribution;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_scf::{
    fock::{Density, FockContribution},
    guess::InitialGuess,
    rhf, rohf, uhf,
};

// Value-order integrals depend on basis centres and real nuclei separately.
// Shell atom labels are never interpreted as nuclear charges on this path.
pub(super) fn energy(
    ctx: &Ctx,
    resolved: &Resolved,
    mol: &Molecule,
    grid_mol: &Molecule,
    basis: &BasisSet,
) -> Result<FragmentEnergy> {
    ctx.check_cancelled()?;
    let engine = MdEngine::new();
    let mut settings = resolved.scf;
    settings.guess = InitialGuess::Core;
    let correlated = resolved.spec.method.method.eq_ignore_ascii_case("MP2");
    settings.keep_integrals = correlated;
    let xc = crate::execute::select_functional(&resolved.spec, &mut Vec::new())?
        .map(|(_, functional)| {
            XcContribution::new(
                ctx,
                grid_mol,
                basis,
                functional,
                resolved.grid.unwrap_or_default(),
            )
        })
        .transpose()?;
    let contribution = xc.as_ref().map(|c| c as &dyn FockContribution);
    let method = resolved.spec.method.method.to_ascii_uppercase();
    let mut result = empty_energy(basis.n_functions());
    if method == "ROHF" {
        let r = rohf::run(ctx, mol, basis, &engine, settings)?;
        result.reference = "ROHF".into();
        result.scf = r.energy_total;
        result.iterations = r.iterations;
        result.residual = r.residual;
    } else if mol.multiplicity == 1 && method != "UHF" {
        let r = rhf::run_with(ctx, mol, basis, &engine, settings, contribution)?;
        result.reference = "RHF".into();
        result.scf = r.energy_total;
        result.iterations = r.iterations;
        result.residual = r.residual;
        result.grid_electrons = xc
            .as_ref()
            .map(|c| c.electrons(ctx, &Density::Restricted(&r.density)))
            .transpose()?;
        if correlated {
            let eri = r
                .eri
                .as_ref()
                .ok_or_else(|| invalid("missing retained fragment ERIs"))?;
            let m = mp2::run_exact(
                ctx,
                eri,
                &r.coefficients,
                &r.orbital_energies,
                r.n_occupied,
                Mp2Settings::default(),
            )?;
            result.correlation = Some(m.correlation);
            result.smallest_denominator = (m.smallest_denominator.is_finite()
                && m.smallest_denominator > 0.0)
                .then_some(m.smallest_denominator);
        }
    } else {
        let r = uhf::run_with(ctx, mol, basis, &engine, settings, contribution)?;
        result.reference = "UHF".into();
        result.scf = r.energy_total;
        result.iterations = r.iterations;
        result.residual = r.residual;
        result.s_squared = Some(r.s_squared);
        result.grid_electrons = xc
            .as_ref()
            .map(|c| {
                c.electrons(
                    ctx,
                    &Density::Unrestricted {
                        alpha: &r.alpha.density,
                        beta: &r.beta.density,
                    },
                )
            })
            .transpose()?;
        if correlated {
            let eri = engine.eri_dense(ctx, basis, Screening::default(), Derivative::Value)?;
            let m = mp2::run_unrestricted(
                ctx,
                &eri,
                spin(&r.alpha),
                spin(&r.beta),
                Mp2Settings::default(),
            )?;
            result.correlation = Some(m.correlation);
            result.smallest_denominator = (m.smallest_denominator.is_finite()
                && m.smallest_denominator > 0.0)
                .then_some(m.smallest_denominator);
        }
    }
    result.total = result.scf + result.correlation.unwrap_or(0.0);
    if !result.total.is_finite()
        || !result.residual.is_finite()
        || [result.grid_electrons, result.s_squared, result.correlation]
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite fragment diagnostic"));
    }
    Ok(result)
}

fn empty_energy(basis_functions: usize) -> FragmentEnergy {
    FragmentEnergy {
        reference: String::new(),
        basis_functions,
        total: 0.0,
        scf: 0.0,
        correlation: None,
        iterations: 0,
        residual: 0.0,
        s_squared: None,
        grid_electrons: None,
        smallest_denominator: None,
    }
}

fn spin(s: &uhf::SpinChannel) -> mp2::Reference<'_> {
    mp2::Reference {
        coefficients: &s.coefficients,
        orbital_energies: &s.orbital_energies,
        occupied: s.n_occupied,
    }
}
