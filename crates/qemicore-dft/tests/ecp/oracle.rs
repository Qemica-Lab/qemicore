use super::*;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::fock::{Density, FockContribution};

// Unscreeened four-index reconstruction, not an SCF Fock/energy helper.
// The legacy molecular XC constructor independently supplies grid diagnostics
// and potentials; it does not use the new owned sampled adapter.
pub(super) fn verify(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    got: &ecp::DftState<'_>,
    which: usize,
) {
    let state = &got.state;
    let term = XcContribution::new(ctx, mol, basis, functional(which), got.grid).unwrap();
    let a = &state.alpha().density;
    let b = &state.beta().density;
    let density = Density::Unrestricted { alpha: a, beta: b };
    let xc = term.evaluate(ctx, &density).unwrap();
    // The ECP route samples through the shared table quadrature, the native
    // contribution through the blocked SCF route (`xc/blocked.rs`): the same
    // sums in a different order, so they agree to rounding, not bitwise.
    close(
        xc.energy,
        got.xc_energy,
        1e-11 * got.xc_energy.abs().max(1.),
    );
    close(
        term.electrons(ctx, &density).unwrap(),
        got.integrated_electrons,
        1e-12 * got.integrated_electrons.abs().max(1.),
    );
    close(
        got.integrated_electrons,
        state.occupation().total() as f64,
        1e-4,
    );
    let v = xc.fock.unwrap();
    let one = |op| {
        MdEngine
            .one_electron(ctx, mol, basis, op, Derivative::Value)
            .unwrap()
    };
    let s = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1., &state.model().hamiltonian.attraction)
        .unwrap();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    let n = basis.n_functions();
    let mut energy = state.energy_ion() + xc.energy;
    for (ch, potential) in [(state.alpha(), v.alpha()), (state.beta(), v.beta())] {
        let p = &ch.density;
        let mut f = h.clone();
        let mut count = 0.;
        for i in 0..n {
            for j in 0..n {
                count += p.get(i, j) * s.get(j, i);
                let mut g = 0.;
                for k in 0..n {
                    for l in 0..n {
                        g += (a.get(k, l) + b.get(k, l)) * eri[((i * n + j) * n + k) * n + l]
                            - state.contribution().exact_exchange
                                * p.get(k, l)
                                * eri[((i * n + k) * n + j) * n + l];
                    }
                }
                energy += p.get(i, j) * (h.get(i, j) + 0.5 * g);
                f.set(i, j, h.get(i, j) + g + potential.get(i, j));
            }
        }
        close(count, ch.n_occupied as f64, 1e-9);
        let fc = f.matmul(&ch.coefficients).unwrap();
        let sc = s.matmul(&ch.coefficients).unwrap();
        for i in 0..n {
            for j in 0..ch.coefficients.cols() {
                close(fc.get(i, j), sc.get(i, j) * ch.orbital_energies[j], 1e-7);
            }
        }
    }
    close(energy, state.energy_total(), 1e-8);
    if mol.atoms.len() == 2 {
        close(
            state.energy_ion(),
            1. / mol.atoms[0].position.distance(&mol.atoms[1].position),
            1e-12,
        );
        assert!((state.energy_ion() - mol.nuclear_repulsion().unwrap()).abs() > 1.);
    }
}
