//! Multiconfiguration pair-density functional theory on CASSCF and
//! state-averaged CASSCF densities: `qemicore_dft::mcpdft` fed by this
//! crate's wavefunctions, as a caller composes them.
//!
//! - **PySCF**, generated once (`fixtures/MCPDFT.md`): `pyscf.mcpdft` total
//!   and on-top energies for H₂ at two distances and LiH, CASSCF(2,2), with
//!   tPBE, tBLYP, tSVWN, their fully translated forms and tPBE0; and the
//!   per-state energies of a two-singlet state average of LiH.
//! - **An unfolded quadrature written here.** The on-top pair density as
//!   the plain quartic sum over every occupied orbital, core included, of
//!   the two-particle density extended over the core, and the translation
//!   written out again — no pair folding, no closed-form core.
//! - **Limits that are exact.** A high-spin triplet has no on-top pair
//!   density, so its translated functional is the parent at the fully
//!   polarised density; stretched H₂ tends to the same limit, where a
//!   restricted Kohn–Sham calculation cannot go.
//! - **The hybrid's ends**, and the refusal of densities of two different
//!   states.
//!
//! Every active space is two electrons in two orbitals.

mod cc_support;

use cc_support::{Molecular, molecular, molecule};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, CasscfResult, Settings, StateAverage};
use qemicore_dft::basis_eval;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::functional::{DENSITY_CUTOFF, Density, Functional};
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::mcpdft::{self, Hamiltonian, Method, OnTopFunctional, PdftEnergy, Wavefunction};
use qemicore_dft::xc::XcIntegrator;
use qemicore_ints::Repulsion;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

// Generated numbers (fixtures/MCPDFT.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "fixtures/mcpdft_pyscf.rs"]
mod pyscf;

/// A molecule, its basis and its closed-shell reference.
struct System {
    mol: Molecule,
    basis: BasisSet,
    scf: Molecular,
    eri: Repulsion,
}

fn system(atoms: &[(&str, [f64; 3])], basis: &str) -> System {
    let ctx = Ctx::new();
    let mol = molecule(atoms, 0);
    let scf = molecular(&ctx, &mol, basis);
    System {
        basis: BasisSet::build(basis, &mol).expect("basis"),
        eri: Repulsion::Dense(scf.eri.clone()),
        mol,
        scf,
    }
}

/// The bond direction of every diatomic here: a unit vector along no axis.
///
/// The angular quadrature is a product rule about z. A diatomic on z has its
/// surfaces of constant on-top ratio on cones about the same axis, so every
/// azimuthal point of a ring sees the kink at `R = 1` (and the fully
/// translated window) at once, and the quadrature of a translated functional
/// converges like a one-dimensional rule across a kink. Off the axis the
/// ring averages over it. Measured on the second singlet of LiH below, tPBE
/// on 140 radial points and degree 53: 3.9e-6 Eh from the converged value on
/// z, 5.6e-7 along this direction; ftPBE 4.1e-4 against 5.8e-5.
const BOND: [f64; 3] = [0.48, 0.6, 0.64];

fn along_bond(distance: f64) -> [f64; 3] {
    BOND.map(|component| component * distance)
}

fn h2(distance: f64) -> System {
    system(&[("H", [0.0; 3]), ("H", along_bond(distance))], "6-31G")
}

fn lih() -> System {
    system(&[("Li", [0.0; 3]), ("H", along_bond(3.015))], "STO-3G")
}

fn tight() -> Settings {
    Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        max_iterations: 200,
        ..Settings::default()
    }
}

/// A grid well past [`GridSettings::fine`], unpruned, for the comparisons
/// with an external program on its own dense grid: the difference left is
/// then the implementations', not this quadrature's.
fn dense() -> GridSettings {
    GridSettings {
        radial: 140,
        angular_degree: 53,
        prune: false,
    }
}

fn singlet() -> Sector {
    Sector { alpha: 1, beta: 1 }
}

impl System {
    fn reference(&self) -> casscf::Reference<'_> {
        casscf::Reference {
            core_hamiltonian: &self.scf.core,
            overlap: &self.scf.overlap,
            eri: &self.scf.eri,
            coefficients: &self.scf.coefficients,
            electrons: 2 * self.scf.occupied,
            nuclear_repulsion: self.scf.nuclear,
        }
    }

    /// Two electrons in the highest occupied and lowest empty orbital.
    fn space(&self) -> ActiveSpace {
        active::window(self.scf.occupied, self.scf.nmo(), 2, 2).expect("window")
    }

    fn casscf(&self, sector: Sector) -> CasscfResult {
        casscf::run(
            &Ctx::new(),
            &self.reference(),
            &self.space(),
            sector,
            tight(),
        )
        .expect("casscf")
    }

    fn grid(&self, settings: GridSettings) -> MolecularGrid {
        MolecularGrid::build(&Ctx::new(), &self.mol, settings).expect("grid")
    }

    /// The pair-density energy of a state given by its two densities in the
    /// orbitals of `result`.
    fn pdft(
        &self,
        result: &CasscfResult,
        one: &[f64],
        two: &[f64],
        functional: &OnTopFunctional,
        grid: &MolecularGrid,
    ) -> PdftEnergy {
        let hamiltonian = Hamiltonian {
            core_hamiltonian: &self.scf.core,
            nuclear_repulsion: self.scf.nuclear,
        };
        let wavefunction = Wavefunction {
            coefficients: &result.coefficients,
            core: &result.space.core,
            active: &result.space.active,
            one,
            two,
        };
        mcpdft::run(
            &Ctx::new(),
            &hamiltonian,
            &self.eri,
            &wavefunction,
            functional,
            &self.basis,
            grid,
        )
        .expect("mcpdft")
    }
}

/// The spin-summed active one-particle density, flat and row-major.
fn spin_summed(density: &casci::OneParticleDensity) -> Vec<f64> {
    let m = density.alpha.rows();
    let mut out = Vec::with_capacity(m * m);
    for t in 0..m {
        for u in 0..m {
            out.push(density.alpha.get(t, u) + density.beta.get(t, u));
        }
    }
    out
}

/// qemicore's name for a PySCF on-top functional string.
fn native_name(pyscf: &str) -> String {
    pyscf.replace("LDA,VWN", "SVWN")
}

#[test]
fn energies_agree_with_pyscf_for_every_functional() {
    let mut worst: f64 = 0.0;
    for (label, sys) in [("h2-1.4", h2(1.4)), ("h2-6.0", h2(6.0)), ("lih", lih())] {
        let result = sys.casscf(singlet());
        let one = spin_summed(&result.density);
        let grid = sys.grid(dense());
        for &(_, name, e_casscf, e_total, e_ot) in
            pyscf::STATE_SPECIFIC.iter().filter(|row| row.0 == label)
        {
            assert!(
                (result.energy_total - e_casscf).abs() < 2e-8,
                "{label}: CASSCF {:.12} against PySCF {e_casscf:.12}",
                result.energy_total
            );
            let method = Method::named(&native_name(name)).expect(name);
            let energy = sys.pdft(
                &result,
                &one,
                &result.two_particle_density,
                &method.functional,
                &grid,
            );
            let total = method
                .energy(result.energy_total, energy.total)
                .expect("hybrid");
            let on_top = (1.0 - method.lambda) * energy.on_top.energy;
            println!(
                "{label:7} {name:10} E {total:.10} (PySCF {e_total:.10}, {:+.1e})  \
                 E_ot {on_top:.10} ({:+.1e})  electrons {:.9}",
                total - e_total,
                on_top - e_ot,
                energy.on_top.electrons
            );
            worst = worst.max((total - e_total).abs());
            // A fully translated gradient functional carries a term of the
            // size of the density gradient that is switched off across
            // 0.9 < R < 1.15. Where the bond is broken that window is a
            // shell a few hundredths of a Bohr thick at the midplane, which
            // neither this grid nor the reference's resolves, and the two
            // programs differ by their quadratures: 5e-6 (ftPBE) and 2e-5 Eh
            // (ftBLYP) here, against 1e-7 for every other row.
            let (total_tolerance, on_top_tolerance) =
                if label == "h2-6.0" && matches!(name, "ftPBE" | "ftBLYP") {
                    (5e-5, 5e-5)
                } else {
                    (5e-7, 1e-6)
                };
            assert!(
                (total - e_total).abs() < total_tolerance,
                "{label} {name} total"
            );
            assert!(
                (on_top - e_ot).abs() < on_top_tolerance,
                "{label} {name} on-top"
            );
        }
    }
    println!("largest deviation from PySCF: {worst:.2e} Eh");
}

#[test]
fn the_quadrature_converges_to_the_reference_with_the_grid() {
    let sys = h2(1.4);
    let result = sys.casscf(singlet());
    let one = spin_summed(&result.density);
    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    let reference = pyscf::STATE_SPECIFIC
        .iter()
        .find(|row| row.0 == "h2-1.4" && row.1 == "tPBE")
        .expect("row")
        .3;
    let mut errors = Vec::new();
    for settings in [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings::fine(),
    ] {
        let grid = sys.grid(settings);
        let energy = sys.pdft(
            &result,
            &one,
            &result.two_particle_density,
            &functional,
            &grid,
        );
        println!(
            "H2 tPBE: {:6} points  E {:.10}  error {:+.2e}  electrons {:.10}  on-top {:.10}",
            energy.on_top.points,
            energy.total,
            energy.total - reference,
            energy.on_top.electrons,
            energy.on_top.on_top_integral
        );
        errors.push((energy.total - reference).abs());
    }
    assert!(errors[0] < 5e-5, "coarse: {:e}", errors[0]);
    assert!(errors[1] < 1e-6, "medium: {:e}", errors[1]);
    assert!(errors[2] < 5e-7, "fine: {:e}", errors[2]);
}

#[test]
fn stretched_hydrogen_keeps_its_atoms() {
    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    let energy_at = |distance: f64| {
        let sys = h2(distance);
        let result = sys.casscf(singlet());
        let one = spin_summed(&result.density);
        let grid = sys.grid(GridSettings::medium());
        let energy = sys.pdft(
            &result,
            &one,
            &result.two_particle_density,
            &functional,
            &grid,
        );
        (sys, result, grid, energy)
    };
    let (_, bound, _, bound_pdft) = energy_at(1.4);
    let (_, far, _, far_pdft) = energy_at(6.0);

    // The pair-density energy stays beside the wavefunction's where the
    // bond is broken; restricted Hartree-Fock is 0.19 Eh above it there.
    assert!((far_pdft.total - far.energy_total).abs() < 5e-3);
    assert!(
        bound_pdft.total < bound.energy_total,
        "correlation is added"
    );
    let well = |near: f64, distant: f64| distant - near;
    let (casscf_well, pdft_well) = (
        well(bound.energy_total, far.energy_total),
        well(bound_pdft.total, far_pdft.total),
    );
    println!("H2 well depth to 6 Bohr: CASSCF {casscf_well:.5}, tPBE {pdft_well:.5} Eh");
    // The exact well of H2 is 0.1745 Eh; CASSCF(2,2)/6-31G has 0.149.
    assert!((pdft_well - 0.1745).abs() < (casscf_well - 0.1745).abs());

    // Further out the on-top pair density vanishes, and the translated
    // functional is the parent at the fully polarised density of two atoms.
    let (sys, result, grid, apart) = energy_at(12.0);
    let ctx = Ctx::new();
    let total = mcpdft::density(
        &ctx,
        &Wavefunction {
            coefficients: &result.coefficients,
            core: &result.space.core,
            active: &result.space.active,
            one: &spin_summed(&result.density),
            two: &result.two_particle_density,
        },
    )
    .expect("density");
    let empty = Matrix::zeros(total.rows(), total.cols());
    let polarised = XcIntegrator::new(&ctx, Box::new(Pbe), grid, &sys.basis)
        .expect("integrator")
        .evaluate(&ctx, &total, &empty)
        .expect("xc");
    println!(
        "H2 at 12 Bohr: E_ot {:.10}, polarised PBE {:.10}, on-top integral {:.2e}",
        apart.on_top.energy, polarised.energy, apart.on_top.on_top_integral
    );
    assert!(apart.on_top.on_top_integral.abs() < 1e-6);
    assert!((apart.on_top.energy - polarised.energy).abs() < 1e-6);
}

#[test]
fn a_high_spin_triplet_is_the_parent_functional_at_the_polarised_density() {
    let sys = h2(1.4);
    let triplet = Sector { alpha: 2, beta: 0 };
    let result = sys.casscf(triplet);
    assert!((result.spin_squared - 2.0).abs() < 1e-10);
    let one = spin_summed(&result.density);
    let grid = sys.grid(GridSettings::medium());
    let ctx = Ctx::new();
    let total = mcpdft::density(
        &ctx,
        &Wavefunction {
            coefficients: &result.coefficients,
            core: &result.space.core,
            active: &result.space.active,
            one: &one,
            two: &result.two_particle_density,
        },
    )
    .expect("density");
    let empty = Matrix::zeros(total.rows(), total.cols());
    let polarised = XcIntegrator::new(&ctx, Box::new(Pbe), grid.clone(), &sys.basis)
        .expect("integrator")
        .evaluate(&ctx, &total, &empty)
        .expect("xc");

    for name in ["tPBE", "ftPBE"] {
        let functional = OnTopFunctional::named(name).expect(name);
        let energy = sys.pdft(
            &result,
            &one,
            &result.two_particle_density,
            &functional,
            &grid,
        );
        // Two electrons of one spin are never at one point.
        assert!(
            energy.on_top.on_top_integral.abs() < 1e-12,
            "{name}: on-top integral {:e}",
            energy.on_top.on_top_integral
        );
        assert!(
            (energy.on_top.energy - polarised.energy).abs() < 1e-10,
            "{name}: {:.12} against polarised PBE {:.12}",
            energy.on_top.energy,
            polarised.energy
        );
        assert!((energy.on_top.electrons - polarised.electrons).abs() < 1e-11);
    }
}

/// `D` and `Γ` of a closed core times an active state, over the `n = c + m`
/// occupied orbitals, core first: `D_ij = 2δ_ij`;
/// `Γ_ijkl = 4δ_ij δ_kl − 2δ_il δ_jk`; `Γ_ijtu = Γ_tuij = 2δ_ij D_tu`;
/// `Γ_ituj = Γ_tiju = −δ_ij D_tu`; and the active blocks as given.
fn over_occupied(core: usize, m: usize, one: &[f64], two: &[f64]) -> (usize, Vec<f64>, Vec<f64>) {
    let n = core + m;
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    let mut d = vec![0.0; n * n];
    let mut g = vec![0.0; n * n * n * n];
    for i in 0..core {
        d[i * n + i] = 2.0;
        for j in 0..core {
            g[at(i, i, j, j)] += 4.0;
            g[at(i, j, j, i)] -= 2.0;
        }
        for t in 0..m {
            for u in 0..m {
                let (a, b, value) = (core + t, core + u, one[t * m + u]);
                g[at(i, i, a, b)] += 2.0 * value;
                g[at(a, b, i, i)] += 2.0 * value;
                g[at(i, a, b, i)] -= value;
                g[at(a, i, i, b)] -= value;
            }
        }
    }
    for t in 0..m {
        for u in 0..m {
            d[(core + t) * n + core + u] = one[t * m + u];
            for v in 0..m {
                for w in 0..m {
                    g[at(core + t, core + u, core + v, core + w)] =
                        two[((t * m + u) * m + v) * m + w];
                }
            }
        }
    }
    (n, d, g)
}

/// tPBE's on-top energy and `∫Π` with no structure used: `ρ`, `∇ρ` and `Π`
/// at every point as plain sums over the `n` occupied orbitals of `D` and
/// `Γ` extended over the core, and the published translation written out.
fn unfolded_tpbe(
    sys: &System,
    grid: &MolecularGrid,
    result: &CasscfResult,
    occupied: &[usize],
    d: &[f64],
    g: &[f64],
) -> (f64, f64) {
    let n = occupied.len();
    let table = basis_eval::evaluate(&Ctx::new(), &sys.basis, &grid.points, true).expect("table");
    let mut energy = 0.0;
    let mut on_top_integral = 0.0;
    for p in 0..grid.len() {
        let mut phi = vec![0.0; n];
        let mut grad = vec![[0.0; 3]; n];
        for (k, &column) in occupied.iter().enumerate() {
            for (mu, chi) in table.row(p).iter().enumerate() {
                let c = result.coefficients.get(mu, column);
                phi[k] += c * chi;
                let dchi = table.gradient(p, mu);
                for axis in 0..3 {
                    grad[k][axis] += c * dchi[axis];
                }
            }
        }
        let mut rho = 0.0;
        let mut grad_rho = [0.0; 3];
        let mut pi = 0.0;
        for a in 0..n {
            for b in 0..n {
                rho += d[a * n + b] * phi[a] * phi[b];
                for axis in 0..3 {
                    grad_rho[axis] +=
                        d[a * n + b] * (grad[a][axis] * phi[b] + phi[a] * grad[b][axis]);
                }
                for c in 0..n {
                    for e in 0..n {
                        let gamma = g[((a * n + b) * n + c) * n + e];
                        pi += 0.5 * gamma * phi[a] * phi[b] * phi[c] * phi[e];
                    }
                }
            }
        }
        on_top_integral += grid.weights[p] * pi;
        if rho < DENSITY_CUTOFF {
            continue;
        }
        let ratio = 4.0 * pi / (rho * rho);
        let zeta = if ratio < 1.0 {
            (1.0 - ratio.max(0.0)).sqrt()
        } else {
            0.0
        };
        let sigma: f64 = grad_rho.iter().map(|x| x * x).sum();
        let (up, down) = (0.5 * (1.0 + zeta), 0.5 * (1.0 - zeta));
        let translated = Density {
            rho_alpha: up * rho,
            rho_beta: down * rho,
            sigma_aa: up * up * sigma,
            sigma_ab: up * down * sigma,
            sigma_bb: down * down * sigma,
        };
        energy += grid.weights[p] * Pbe.evaluate(&translated).e;
    }
    (energy, on_top_integral)
}

#[test]
fn the_folded_quadrature_is_the_plain_quartic_sum_over_every_occupied_orbital() {
    let sys = lih();
    let result = sys.casscf(singlet());
    let one = spin_summed(&result.density);
    let two = &result.two_particle_density;
    let grid = sys.grid(GridSettings::coarse());

    let occupied: Vec<usize> = result
        .space
        .core
        .iter()
        .chain(&result.space.active)
        .copied()
        .collect();
    let (n, d, g) = over_occupied(
        result.space.core.len(),
        result.space.active.len(),
        &one,
        two,
    );

    let (energy, on_top_integral) = unfolded_tpbe(&sys, &grid, &result, &occupied, &d, &g);

    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    let got = sys.pdft(&result, &one, two, &functional, &grid);
    assert!(
        (got.on_top.energy - energy).abs() < 1e-11,
        "{:.13} against the unfolded sum {energy:.13}",
        got.on_top.energy
    );
    assert!((got.on_top.on_top_integral - on_top_integral).abs() < 1e-11);

    // The parts are the wavefunction's own: the classical energy plus what
    // the wavefunction has in place of the functional is its total energy.
    let hamiltonian = &result.orbital_hamiltonian;
    let mut exchange_correlation = 0.0;
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                for e in 0..n {
                    let integral = hamiltonian.two_body[((occupied[a]
                        * hamiltonian.one_body.rows()
                        + occupied[b])
                        * hamiltonian.one_body.rows()
                        + occupied[c])
                        * hamiltonian.one_body.rows()
                        + occupied[e]];
                    let pair = g[((a * n + b) * n + c) * n + e] - d[a * n + b] * d[c * n + e];
                    exchange_correlation += 0.5 * integral * pair;
                }
            }
        }
    }
    assert!(
        (got.classical.total() + exchange_correlation - result.energy_total).abs() < 1e-9,
        "classical {:.10} + wavefunction exchange-correlation {exchange_correlation:.10} \
         against CASSCF {:.10}",
        got.classical.total(),
        result.energy_total
    );
}

#[test]
fn each_state_of_an_average_has_its_own_energy_and_states_are_not_mixed() {
    let sys = lih();
    let ctx = Ctx::new();
    let space = sys.space();
    let m = space.orbitals();
    let average = StateAverage::equal(2).expect("average");
    let result =
        casscf::run_state_averaged(&ctx, &sys.reference(), &space, singlet(), &average, tight())
            .expect("state-averaged casscf");
    let states = result.state_average.as_ref().expect("states");
    let grid = sys.grid(dense());

    // Each state's own densities in the shared orbitals.
    let densities: Vec<(Vec<f64>, Vec<f64>)> = states
        .iter()
        .map(|state| {
            let one = casci::one_particle_density(&ctx, m, singlet(), &state.wavefunction)
                .expect("one-particle density");
            let two = casscf::two_particle_density(&ctx, m, singlet(), &state.wavefunction)
                .expect("two-particle density");
            (spin_summed(&one), two)
        })
        .collect();

    for &(name, e_casscf, e_states) in pyscf::LIH_STATE_AVERAGED {
        let method = Method::named(name).expect(name);
        for (index, state) in states.iter().enumerate() {
            assert!(
                (state.energy_total - e_casscf[index]).abs() < 5e-8,
                "state {index}: CASSCF {:.12} against PySCF {:.12}",
                state.energy_total,
                e_casscf[index]
            );
            let (one, two) = &densities[index];
            let energy = sys.pdft(&result, one, two, &method.functional, &grid);
            let total = method
                .energy(state.energy_total, energy.total)
                .expect("hybrid");
            println!(
                "LiH SA(2) state {index} {name:6} E {total:.10} (PySCF {:.10}, {:+.1e})",
                e_states[index],
                total - e_states[index]
            );
            // The second singlet is an open-shell state, where the fully
            // translated window crosses regions of appreciable density: its
            // ftPBE energy is quadrature-limited at 6e-5 Eh on this grid
            // (and moves by 1e-5 between the reference's own grids).
            let tolerance = if name == "ftPBE" && index == 1 {
                2e-4
            } else {
                1e-6
            };
            assert!(
                (total - e_states[index]).abs() < tolerance,
                "{name} state {index}"
            );

            // The ends of the hybrid are the two energies themselves.
            assert_eq!(
                mcpdft::hybrid(1.0, state.energy_total, energy.total)
                    .expect("one")
                    .to_bits(),
                state.energy_total.to_bits()
            );
            assert_eq!(
                mcpdft::hybrid(0.0, state.energy_total, energy.total)
                    .expect("zero")
                    .to_bits(),
                energy.total.to_bits()
            );
        }
    }

    // One state's pairs with the other's density is not a state.
    let functional = OnTopFunctional::named("tPBE").expect("tPBE");
    let mixed = Wavefunction {
        coefficients: &result.coefficients,
        core: &result.space.core,
        active: &result.space.active,
        one: &densities[0].0,
        two: &densities[1].1,
    };
    let err = mcpdft::on_top(&ctx, &functional, &mixed, &sys.basis, &grid).expect_err("mixed");
    assert!(matches!(err, QError::InvalidInput { .. }), "{err:?}");

    // Multi-state pair-density methods are not names here.
    for name in ["CMS-tPBE", "XMS-tPBE", "L-tPBE", "tPBE-SI"] {
        assert!(matches!(
            Method::named(name),
            Err(QError::Unsupported { .. })
        ));
    }
}
