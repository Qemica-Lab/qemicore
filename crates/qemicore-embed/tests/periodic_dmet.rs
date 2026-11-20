//! Lattice DMET against theorems (no interaction, the mean-field solver, a
//! fragment that is the whole cluster), against a closed form for one-site
//! fragments, against exact diagonalisation of a small ring, against the
//! energies and double occupancies of the paper that introduced the method,
//! and against the Bethe-ansatz energy of the Hubbard chain.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_embed::ScfSettings;
use qemicore_embed::Solver;
use qemicore_embed::lattice::{
    self, Basis, Boundary, Hopping, HubbardParameters, Interaction, Lattice,
};
use qemicore_embed::periodic_dmet::{self, DmetResult, Fit, Settings};
use qemicore_tensor::dense::Matrix;
use support::in_pool;

const PERIODIC: [Boundary; 3] = [Boundary::Periodic; 3];

const ANTIPERIODIC: [Boundary; 3] = [
    Boundary::Antiperiodic,
    Boundary::Periodic,
    Boundary::Periodic,
];

/// A Hubbard chain of `sites` sites, closed as `boundary` says, cut into
/// fragments of `fragment` sites.
fn chain(
    sites: usize,
    fragment: usize,
    boundary: [Boundary; 3],
    parameters: &HubbardParameters,
) -> Lattice {
    lattice::hubbard([sites, 1, 1], boundary, parameters)
        .expect("chain")
        .supercell([fragment, 1, 1])
        .expect("fragments")
}

/// A Hubbard ring of `sites` sites cut into fragments of `fragment` sites.
fn ring(sites: usize, fragment: usize, parameters: &HubbardParameters) -> Lattice {
    chain(sites, fragment, PERIODIC, parameters)
}

fn dmet(ctx: &Ctx, lattice: &Lattice, settings: Settings) -> DmetResult {
    periodic_dmet::run(ctx, lattice, settings).expect("dmet")
}

/// Band energy per site of a half-filled ring of `4m + 2` sites, hopping
/// one; the same expression holds for `4m` sites closed antiperiodically.
fn ring_energy(sites: usize) -> f64 {
    -4.0 / (sites as f64 * (std::f64::consts::PI / sites as f64).sin())
}

/// `J_n(x) = (1/π) ∫₀^π cos(nτ − x sin τ) dτ` by the trapezoidal rule, which
/// converges geometrically for this periodic integrand; 256 panels resolve
/// arguments up to the 90 used here to round-off.
fn bessel(n: f64, x: f64) -> f64 {
    let panels = 256;
    let mut acc = 0.0;
    for k in 0..=panels {
        let tau = std::f64::consts::PI * f64::from(k) / f64::from(panels);
        let weight = if k == 0 || k == panels { 0.5 } else { 1.0 };
        acc += weight * (n * tau - x * tau.sin()).cos();
    }
    acc / f64::from(panels)
}

/// The Lieb–Wu ground-state energy per site of the half-filled Hubbard chain
/// with hopping one (E. H. Lieb and F. Y. Wu, Phys. Rev. Lett. 20, 1445
/// (1968)): `e(U) = −4 ∫₀^∞ J₀(ω) J₁(ω) / [ω (1 + exp(ωU/2))] dω`, by
/// Simpson's rule with `panels` panels up to `ω = 90/U + 10`, where the
/// integrand is below `e⁻⁴⁵`.
fn bethe_ansatz(u: f64, panels: usize) -> f64 {
    let upper = 90.0 / u + 10.0;
    let step = upper / panels as f64;
    let integrand = |omega: f64| {
        if omega == 0.0 {
            0.25
        } else {
            bessel(0.0, omega) * bessel(1.0, omega) / (omega * (1.0 + (0.5 * omega * u).exp()))
        }
    };
    let mut acc = integrand(0.0) + integrand(upper);
    for k in 1..panels {
        acc += integrand(step * k as f64) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    -4.0 * acc * step / 3.0
}

/// Without interaction the cluster's ground state is the lattice
/// determinant: the energy is the band energy in closed form for fragments
/// of one, two and three sites and for a two-orbital cell, the correlation
/// potential stays zero, the loop stops at once and the embedding term is a
/// zero bound.
#[test]
fn without_interaction_any_fragment_gives_the_band_energy_and_no_potential() {
    let ctx = Ctx::new();
    let free = HubbardParameters::one_band(1.0, 0.0);
    for (sites, fragment) in [(10, 1), (10, 2), (18, 3)] {
        let result = dmet(&ctx, &ring(sites, fragment, &free), Settings::default());
        assert!(
            (result.energy_per_orbital - ring_energy(sites)).abs() < 1e-10,
            "{sites}/{fragment}: {}",
            result.energy_per_orbital
        );
        assert!(result.correlation_potential.max_abs() < 1e-8);
        assert!(result.converged && result.history.len() == 1);
        assert!(result.electron_error.abs() < 1e-10 && result.chemical_potential == 0.0);
        let term = result.embedding_error.as_ref().expect("bound");
        assert_eq!((term.plus, term.minus), (0.0, 0.0));
        assert_eq!(result.errors[2].basis, Basis::Bound);
    }
    // Two orbitals with a crystal field and an inter-orbital hopping: the
    // reference is the lattice module's own band energy, a k-space sum.
    let mut two = lattice::hubbard(
        [6, 1, 1],
        PERIODIC,
        &HubbardParameters {
            orbitals: 2,
            hopping: 1.0,
            levels: vec![-0.4, 0.9],
            u: 0.0,
            u_prime: 0.0,
            j: 0.0,
            v: 0.0,
            electrons: 2.0,
        },
    )
    .expect("two");
    for hop in &mut two.hoppings {
        if hop.vector != [0, 0, 0] {
            hop.matrix[1] = 0.25;
            hop.matrix[2] = 0.25;
        }
    }
    let mean = lattice::run(&ctx, &two, lattice::Settings::default()).expect("mean");
    let result = dmet(&ctx, &two, Settings::default());
    assert!((result.energy_per_cell - mean.energy_per_cell).abs() < 1e-10);
}

/// With the mean-field solver the embedding is exact at the mean-field
/// level: the energy is the lattice Hartree–Fock energy — the closed form
/// `e_band + U/4` for the chain, and the lattice module's own for a model
/// with an inter-site repulsion and two orbitals — and no potential appears.
#[test]
fn the_mean_field_solver_reproduces_lattice_hartree_fock() {
    let ctx = Ctx::new();
    let settings = Settings {
        solver: Solver::MeanField,
        ..Settings::default()
    };
    let u = 4.0;
    for fragment in [1, 2] {
        let result = dmet(
            &ctx,
            &ring(10, fragment, &HubbardParameters::one_band(1.0, u)),
            settings,
        );
        let exact = ring_energy(10) + 0.25 * u;
        assert!(
            (result.energy_per_orbital - exact).abs() < 1e-9,
            "{fragment}"
        );
        assert!((result.mean_field_energy_per_cell - exact * fragment as f64).abs() < 1e-9);
        assert!(result.correlation_potential.max_abs() < 1e-7);
        assert!(result.converged && result.embedding_error.is_some());
    }
    let extended = HubbardParameters {
        orbitals: 2,
        hopping: 1.0,
        levels: vec![-0.2, 0.3],
        u: 2.0,
        u_prime: 1.2,
        j: 0.3,
        v: 0.4,
        electrons: 2.0,
    };
    let twisted = [
        Boundary::Antiperiodic,
        Boundary::Periodic,
        Boundary::Periodic,
    ];
    let model = lattice::hubbard([4, 1, 1], twisted, &extended).expect("extended");
    let mean = lattice::run(&ctx, &model, lattice::Settings::default()).expect("mean");
    let result = dmet(&ctx, &model, settings);
    assert!(
        (result.energy_per_cell - mean.energy_per_cell).abs() < 1e-8,
        "{} vs {}",
        result.energy_per_cell,
        mean.energy_per_cell
    );
}

/// A fragment that is the whole cluster has no bath and is solved exactly:
/// the Hubbard dimer's `U/2 − (U²/4 + 4t²)^½`, as one cell of two orbitals
/// and as a ring of two sites (whose one bond counts twice).
#[test]
fn the_hubbard_dimer_as_one_fragment_is_exact() {
    let ctx = Ctx::new();
    let (t, u) = (1.0_f64, 3.0_f64);
    let mut interaction = Interaction::none(2);
    interaction.density[0] = u;
    interaction.density[3] = u;
    let dimer = Lattice {
        orbitals: 2,
        cells: [1, 1, 1],
        boundary: PERIODIC,
        hoppings: vec![Hopping {
            vector: [0, 0, 0],
            matrix: vec![0.0, -t, -t, 0.0],
        }],
        interaction,
        electrons_per_cell: 2.0,
        inherited: Vec::new(),
        notes: Vec::new(),
    };
    let result = dmet(&ctx, &dimer, Settings::default());
    let exact = 0.5 * u - (0.25 * u * u + 4.0 * t * t).sqrt();
    assert!(
        (result.energy_per_cell - exact).abs() < 1e-11,
        "{}",
        result.energy_per_cell
    );
    assert!(result.singular_values.is_empty() && result.cluster.core_pairs == 0);
    assert_eq!(result.errors[2].basis, Basis::Bound);

    let pair = ring(2, 2, &HubbardParameters::one_band(t, u));
    let doubled = 0.5 * u - (0.25 * u * u + 16.0 * t * t).sqrt();
    let result = dmet(&ctx, &pair, Settings::default());
    assert!((result.energy_per_cell - doubled).abs() < 1e-11);
}

/// One-site DMET of the half-filled chain in closed form.
///
/// The bath of site 0 is the normalised column `D_e0` of the lattice
/// determinant. `D` is a projector with `D_00 = ½`, so that column has norm
/// `½` and the hopping from the site to its bath is `v = −4 D_10 = e₀`, the
/// band energy per site; particle–hole symmetry puts the bath level at the
/// site's. The cluster is a two-site Anderson model whose singlet ground
/// state lives in the 2 × 2 block of the covalent singlet and the symmetric
/// ionic one, `[[−U/4, 2v], [2v, U/4]]`: with `R = (U²/16 + 4v²)^½`
///
/// ```text
/// ⟨n↑n↓⟩ = ¼ (1 − U/4R),     E/site = −2v²/R + U ⟨n↑n↓⟩ .
/// ```
///
/// A one-site potential is a constant, so nothing is fitted and this is the
/// method's own answer on any ring, by a route that shares no routine with
/// the crate. In the thermodynamic limit `v = −4/π`, which is how the
/// one-site curves of the paper's figures were checked.
#[test]
fn one_site_fragments_of_the_half_filled_chain_have_a_closed_form() {
    let ctx = Ctx::new();
    for (sites, boundary, u) in [
        (22, PERIODIC, 1.0),
        (102, PERIODIC, 4.0),
        (40, ANTIPERIODIC, 8.0),
        (480, ANTIPERIODIC, 2.0),
        (10, PERIODIC, 20.0),
    ] {
        let v = ring_energy(sites);
        let r = (u * u / 16.0 + 4.0 * v * v).sqrt();
        let double = 0.25 * (1.0 - 0.25 * u / r);
        let energy = -2.0 * v * v / r + u * double;
        let result = dmet(
            &ctx,
            &chain(sites, 1, boundary, &HubbardParameters::one_band(1.0, u)),
            Settings::default(),
        );
        assert!(
            (result.energy_per_orbital - energy).abs() < 1e-10,
            "{sites} sites, U = {u}: {} against {energy}",
            result.energy_per_orbital
        );
        assert!((result.double_occupancy[0] - double).abs() < 1e-10);
        assert!(result.converged && result.history.len() == 1);
    }
}

/// Energy per site of the half-filled chain in Fig. 1(a) of G. Knizia and
/// G. K.-L. Chan, Phys. Rev. Lett. 109, 186404 (2012), arXiv:1204.5783v2:
/// `(U, [Bethe ansatz, 1-site, 2-site, 4-site DMET])`.
///
/// **Read from the figure**, which is a vector graphic in the arXiv version:
/// these are the curves' vertices at `⟨n⟩ = 1`, converted with the axis
/// frame's coordinates (`0` at 290.844 and `1.2` at 1846.04 on the page).
/// The reading precision is `2e-5` — the coordinates are printed to `0.01`,
/// which is `8e-6`, and the frame and the curves' own zero differ by
/// `1.2e-5` — and the test below measures it on the figure's Bethe-ansatz
/// curve before using the others.
const FIGURE_1A: [(f64, [f64; 4]); 3] = [
    (1.0, [-1.040_360, -1.041_571, -1.040_668, -1.040_468]),
    (4.0, [-0.573_716, -0.550_653, -0.551_517, -0.560_792]),
    (8.0, [-0.327_519, -0.236_654, -0.291_383, -0.312_723]),
];

/// Double occupancy at half filling in Fig. 2 of the same paper, read the
/// same way (`0` at 290.641 and `0.25` at 1845.84): `(U, [Bethe ansatz,
/// 1-site, 2-site, 4-site DMET])`. Reading precision `2e-6`.
const FIGURE_2: [(f64, [f64; 4]); 4] = [
    (1.0, [0.215_369, 0.225_574, 0.221_737, 0.218_184]),
    (2.0, [0.175_453, 0.201_834, 0.191_697, 0.182_790]),
    (4.0, [0.100_241, 0.158_619, 0.118_432, 0.103_974]),
    (8.0, [0.036_640, 0.095_584, 0.037_737, 0.036_005]),
];

/// Largest accepted distance from an energy read from Fig. 1(a).
const ENERGY_READING: f64 = 3e-5;

/// Largest accepted distance from a double occupancy read from Fig. 2.
const OCCUPANCY_READING: f64 = 5e-6;

/// The published DMET of the half-filled chain is reproduced on the paper's
/// own lattice — 480 sites, antiperiodic — in its own formulation: a
/// non-interacting bath, the correlation potential fitted to the whole
/// cluster density, spin-restricted.
///
/// The figures are first calibrated on their Bethe-ansatz curves against the
/// Lieb–Wu quadrature (the double occupancy is `dE/dU`), then the one- and
/// two-site energies and double occupancies are compared. The paper's text
/// gives the one-site error as 0.12 % at `U = 1` and 4 % at `U = 4`; both
/// are asserted. Its four-site numbers are in the tables for the record: a
/// four-site cluster is 4900 determinants, above this crate's exact solver.
///
/// What this settles: the distance of the two-site energy from the Bethe
/// ansatz at strong coupling — 3.9 % at `U = 4`, 11 % at `U = 8` — is the
/// published method's, digit for digit, and not a defect of this
/// implementation.
#[test]
fn the_published_energies_and_double_occupancies_are_reproduced() {
    let ctx = Ctx::new();
    println!("U   sites  E (paper)   E (here)    d (paper)  d (here)");
    for (u, occupancy) in FIGURE_2 {
        let exact = bethe_ansatz(u, 20_000);
        let slope = (bethe_ansatz(u + 1e-3, 20_000) - bethe_ansatz(u - 1e-3, 20_000)) / 2e-3;
        assert!((occupancy[0] - slope).abs() < OCCUPANCY_READING, "{u}");
        let at = |table: &[(f64, f64)]| {
            table
                .iter()
                .find(|row| (row.0 - u).abs() < 1e-12)
                .map(|row| row.1)
        };
        let energy = FIGURE_1A
            .iter()
            .find(|row| (row.0 - u).abs() < 1e-12)
            .map(|row| row.1);
        if let Some(energy) = energy {
            assert!((energy[0] - exact).abs() < ENERGY_READING, "{u}");
        }
        let parameters = HubbardParameters::one_band(1.0, u);
        for (column, fragment) in [(1, 1), (2, 2)] {
            // From `U = 4` on the two-site lattice determinant is gapped by
            // its own potential and the energy has stopped moving with the
            // lattice at 100 sites (to 1e-8, measured against 480), so the
            // shorter lattice stands for the paper's there.
            let sites = if fragment == 2 && u >= 4.0 { 100 } else { 480 };
            let result = dmet(
                &ctx,
                &chain(sites, fragment, ANTIPERIODIC, &parameters),
                Settings::default(),
            );
            assert!(result.converged);
            let double = result.double_occupancy.iter().sum::<f64>() / fragment as f64;
            println!(
                "{u:<3} {fragment:<6} {:<11} {:<11.6} {:<10.6} {double:.6}",
                energy.map_or("--".to_owned(), |e| format!("{:.6}", e[column])),
                result.energy_per_orbital,
                occupancy[column],
            );
            assert!(
                (double - occupancy[column]).abs() < OCCUPANCY_READING,
                "U = {u}, {fragment} site(s): {double}"
            );
            if let Some(energy) = energy {
                assert!(
                    (result.energy_per_orbital - energy[column]).abs() < ENERGY_READING,
                    "U = {u}, {fragment} site(s): {}",
                    result.energy_per_orbital
                );
            }
            // The text of the paper, page 3: single-site DMET at half
            // filling in one dimension "is accurate to 0.12% at U = 1, and
            // 4% at U = 4".
            if let (1, Some(quoted)) = (fragment, at(&[(1.0, 0.0012), (4.0, 0.04)])) {
                let error = ((result.energy_per_orbital - exact) / exact).abs();
                assert!((error - quoted).abs() < 0.1 * quoted, "U = {u}: {error}");
            }
        }
    }
}

/// The half-filled Hubbard chain against the Bethe ansatz.
///
/// The quadrature is converged: doubling its panels changes `e(U)` by less
/// than `1e-9`, and `e(4)` is the published `−0.5737`. The chain has 102
/// sites; going from 50 to 102 sites changes the two-site DMET energy by
/// `6e-4` at `U = 1` and by `1e-6` at `U = 4`, so with a `1/L²` law the
/// remaining finite-size error is about `2e-4` at small `U` and nothing at
/// large.
///
/// Measured, two-site fragments, non-interacting bath, fit to the whole
/// cluster density (DMET minus Bethe ansatz, relative): `U = 1`: −0.05 %,
/// `U = 2`: +0.17 %, `U = 4`: +3.9 %, `U = 8`: +11 %. These are the
/// method's errors at this fragment size and not this implementation's: the
/// same calculation on the paper's lattice reproduces its published two-site
/// curve to the precision the figure can be read
/// ([`the_published_energies_and_double_occupancies_are_reproduced`]), and
/// that curve is 3.9 % and 11 % above its own Bethe-ansatz curve at `U = 4`
/// and `8`. The brackets asserted are those numbers with room.
#[test]
fn the_hubbard_chain_against_the_bethe_ansatz() {
    let ctx = Ctx::new();
    assert!((bethe_ansatz(4.0, 20_000) - bethe_ansatz(4.0, 40_000)).abs() < 1e-9);
    assert!((bethe_ansatz(4.0, 20_000) + 0.5737).abs() < 5e-5);
    // The Bessel functions against tabulated values (Abramowitz and Stegun,
    // table 9.1).
    assert!((bessel(0.0, 1.0) - 0.765_197_686_6).abs() < 1e-10);
    assert!((bessel(1.0, 1.0) - 0.440_050_585_7).abs() < 1e-10);
    assert!((bessel(0.0, 10.0) + 0.245_935_764_5).abs() < 1e-10);

    let sites = 102;
    println!(
        "U      Bethe ansatz   DMET(1 site)   DMET(2 sites)  rel.err(1)  rel.err(2)  iterations"
    );
    for (u, bracket) in [(1.0, 0.002), (2.0, 0.005), (4.0, 0.05), (8.0, 0.13)] {
        let exact = bethe_ansatz(u, 20_000);
        let parameters = HubbardParameters::one_band(1.0, u);
        let one = dmet(&ctx, &ring(sites, 1, &parameters), Settings::default());
        let two = dmet(&ctx, &ring(sites, 2, &parameters), Settings::default());
        let error = |result: &DmetResult| (result.energy_per_orbital - exact) / exact.abs();
        println!(
            "{u:<6} {exact:<14.8} {:<14.8} {:<14.8} {:<+11.4e} {:<+11.4e} {}",
            one.energy_per_orbital,
            two.energy_per_orbital,
            error(&one),
            error(&two),
            two.history.len()
        );
        assert!(two.converged && one.converged);
        assert!(error(&two).abs() < bracket, "U = {u}: {}", error(&two));
        // Particle–hole symmetry at half filling: no chemical-potential
        // shift is needed, the mean-field Fermi level is U/2, every site
        // holds one electron and the potential has no diagonal.
        for result in [&one, &two] {
            assert!(result.chemical_potential.abs() < 1e-9);
            assert!((result.fermi_level - 0.5 * u).abs() < 1e-9);
            assert!(result.electron_error.abs() < 1e-9);
            for p in 0..result.cluster.fragment_orbitals {
                assert!((result.density.get(p, p) - 1.0).abs() < 1e-9);
                assert!(result.correlation_potential.get(p, p).abs() < 1e-8);
                assert!(result.double_occupancy[p] < 0.25);
            }
        }
        // A single site at half filling has no potential to fit.
        assert_eq!(one.history.len(), 1);
        // The larger fragment is the more accurate at strong coupling.
        if u >= 4.0 {
            assert!(error(&two).abs() < error(&one).abs());
        }
        let term = periodic_dmet::size_term(&one, &two);
        assert_eq!(term.basis, Basis::Measured);
        assert!(
            (term.value.expect("measured")
                - (two.energy_per_orbital - one.energy_per_orbital).abs())
            .abs()
                < 1e-15
        );
        assert!(two.embedding_error.is_none() && two.errors[2].value.is_none());
        assert!(two.errors[0].value.expect("fit residual") > 0.0);
    }
}

/// Fragment enlargement at `U = 4`, one-shot (`u = 0`), on 30 sites: one,
/// two and three sites, reported. The sequence is not monotone, one-shot or
/// self-consistent (the paper shows one, two and four sites, never three),
/// so nothing about its order is asserted; a four-site fragment needs 4900
/// determinants and is refused by the exact solver's ceiling of 4096.
#[test]
fn fragment_enlargement_is_reported_and_the_ceiling_is_enforced() {
    let ctx = Ctx::new();
    let parameters = HubbardParameters::one_band(1.0, 4.0);
    let exact = bethe_ansatz(4.0, 20_000);
    let one_shot = Settings {
        self_consistent: false,
        ..Settings::default()
    };
    for fragment in [1, 2, 3] {
        let result = dmet(&ctx, &ring(30, fragment, &parameters), one_shot);
        println!(
            "one-shot, 30 sites, U = 4, {fragment}-site fragment: {:.8} (Bethe ansatz {exact:.8}, \
             relative error {:+.3e})",
            result.energy_per_orbital,
            (result.energy_per_orbital - exact) / exact.abs()
        );
        assert!(result.converged && result.history.len() == 1);
        assert!(((result.energy_per_orbital - exact) / exact).abs() < 0.06);
        assert!(result.errors[0].value.is_none());
    }
    let twisted = [
        Boundary::Antiperiodic,
        Boundary::Periodic,
        Boundary::Periodic,
    ];
    let four = lattice::hubbard([12, 1, 1], twisted, &parameters)
        .expect("chain")
        .supercell([4, 1, 1])
        .expect("fragments");
    let error = periodic_dmet::run(&ctx, &four, Settings::default()).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("4096"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// Away from half filling the chemical potential is fitted: two electrons on
/// a ring of six sites, two-site fragments, against the exact ground state
/// of the ring from the dense determinant solver on the ring's own
/// Hamiltonian. The fragment holds its two thirds of an electron per site to
/// `1e-8`; the energy is within one per cent.
#[test]
fn a_doped_ring_conserves_its_electrons_and_is_close_to_exact_diagonalisation() {
    let ctx = Ctx::new();
    let (sites, u) = (6, 4.0);
    let parameters = HubbardParameters {
        electrons: 1.0 / 3.0,
        ..HubbardParameters::one_band(1.0, u)
    };
    let result = dmet(&ctx, &ring(sites, 2, &parameters), Settings::default());
    assert!(result.converged);
    assert!(
        result.electron_error.abs() < 1e-8,
        "{}",
        result.electron_error
    );
    assert!(result.chemical_potential.abs() > 1e-4);

    let mut one_body = Matrix::zeros(sites, sites);
    let mut two_body = vec![0.0; sites * sites * sites * sites];
    for p in 0..sites {
        let q = (p + 1) % sites;
        one_body.set(p, q, -1.0);
        one_body.set(q, p, -1.0);
        two_body[((p * sites + p) * sites + p) * sites + p] = u;
    }
    let exact = casci::run(
        &ctx,
        &ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        },
        Sector { alpha: 1, beta: 1 },
    )
    .expect("exact")
    .active_energy
        / sites as f64;
    println!(
        "doped ring: DMET {:.8}, exact {exact:.8}, mu {:.6}",
        result.energy_per_orbital, result.chemical_potential
    );
    assert!(((result.energy_per_orbital - exact) / exact).abs() < 0.01);
}

/// The cluster as a quantum region: its Hamiltonian reproduces, through an
/// independent exact solve, the densities the fragment energy was assembled
/// from — the democratic formula evaluated here from the region alone gives
/// the reported energy.
#[test]
fn the_exported_region_carries_the_cluster_the_energy_came_from() {
    let ctx = Ctx::new();
    let u = 4.0;
    let model = ring(10, 2, &HubbardParameters::one_band(1.0, u));
    let result = dmet(&ctx, &model, Settings::default());
    let region = result.region(&ctx, ScfSettings::default()).expect("region");
    assert_eq!(region.hamiltonian.one_body.rows(), 4);
    assert_eq!(
        (region.alpha, region.beta, region.frozen_orbitals),
        (2, 2, 3)
    );
    assert_eq!(region.orbitals.rows(), 10);
    assert_eq!(region.classical_energy.to_bits(), 0.0_f64.to_bits());
    let sector = Sector { alpha: 2, beta: 2 };
    let exact = casci::run(&ctx, &region.hamiltonian, sector).expect("exact");
    assert!(exact.active_energy < region.mean_field_energy);
    let density = casci::one_particle_density(&ctx, 4, sector, &exact).expect("density");
    // Kinetic part: bare hopping between fragment site p and any site q,
    // through the cluster orbitals; interaction part: U⟨n↑n↓⟩ on the
    // fragment, from the solver's double occupancies.
    let mut energy = 0.0;
    for p in 0..2 {
        for b in 0..4 {
            let gamma = density.alpha.get(p, b) + density.beta.get(p, b);
            assert!((gamma - result.density.get(p, b)).abs() < 1e-9);
            let mut hop = 0.0;
            for q in 0..10 {
                let neighbour = q == (p + 1) % 10 || p == (q + 1) % 10;
                if neighbour {
                    hop -= region.orbitals.get(q, b);
                }
            }
            energy += hop * gamma;
        }
        energy += u * result.double_occupancy[p];
    }
    assert!((energy - result.energy_per_cell).abs() < 1e-9, "{energy}");
}

/// What the method does not do is refused by name, and a loop that runs out
/// of iterations comes back with its history instead of an energy that
/// looks converged.
#[test]
fn refusals_and_a_loop_that_does_not_converge() {
    let ctx = Ctx::new();
    let parameters = HubbardParameters::one_band(1.0, 4.0);
    let model = ring(10, 2, &parameters);
    let refused = |settings: Settings, code: &str| {
        let error = periodic_dmet::run(&ctx, &model, settings).unwrap_err();
        assert_eq!(error.code(), code, "{error}");
        assert_eq!(ctx.memory().used(), 0);
    };
    for solver in [Solver::Ccsd, Solver::CcsdT, Solver::Mp2] {
        refused(
            Settings {
                solver,
                ..Settings::default()
            },
            "UNSUPPORTED",
        );
    }
    for settings in [
        Settings {
            bath_threshold: 0.5,
            ..Settings::default()
        },
        Settings {
            potential_convergence: 0.0,
            ..Settings::default()
        },
        Settings {
            max_iterations: 0,
            ..Settings::default()
        },
        Settings {
            damping: 0.0,
            ..Settings::default()
        },
        Settings {
            electron_tolerance: f64::NAN,
            ..Settings::default()
        },
    ] {
        refused(settings, "INVALID_INPUT");
    }
    // Five electrons on five sites; eight sites with an open shell.
    let odd = lattice::hubbard([5, 1, 1], PERIODIC, &parameters).expect("odd");
    assert_eq!(
        periodic_dmet::run(&ctx, &odd, Settings::default())
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let open = periodic_dmet::run(&ctx, &ring(8, 2, &parameters), Settings::default()).unwrap_err();
    assert!(open.to_string().contains("open-shell"), "{open}");

    let short = dmet(
        &ctx,
        &model,
        Settings {
            max_iterations: 2,
            ..Settings::default()
        },
    );
    assert!(!short.converged);
    assert_eq!(short.history.len(), 2);
    assert!(short.history[1].potential_change.expect("change") > 1e-6);
    assert_eq!(short.require_converged().unwrap_err().code(), "SCF_NO_CONV");
    // The fragment-only fit is the other stated choice: it matches the
    // fragment block exactly, so its residual vanishes.
    let fragment = dmet(
        &ctx,
        &model,
        Settings {
            fit: Fit::Fragment,
            ..Settings::default()
        },
    );
    assert!(fragment.converged);
    assert!(fragment.errors[0].value.expect("residual") < 1e-9);
    assert!(fragment.require_converged().is_ok());
}

/// Memory is admitted before anything is built and released on every exit,
/// a cancelled context stops the calculation, and the energy is the same to
/// the bit on one, two and eight threads.
#[test]
fn memory_cancellation_and_thread_count() {
    let parameters = HubbardParameters::one_band(1.0, 4.0);
    let model = ring(10, 2, &parameters);
    let bytes = periodic_dmet::workspace_bytes(10, 2).expect("bytes");
    assert_eq!(bytes % (1 << 20), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = periodic_dmet::run(&short, &model, Settings::default()).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);
    let roomy = Ctx::new().with_memory_limit(bytes + (64 << 20));
    periodic_dmet::run(&roomy, &model, Settings::default()).expect("fits");
    assert_eq!(roomy.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        periodic_dmet::run(&cancelled, &model, Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(periodic_dmet::workspace_bytes(usize::MAX, usize::MAX).is_err());

    let bits = |threads| {
        in_pool(threads, || {
            let result = dmet(&Ctx::new(), &model, Settings::default());
            (
                result.energy_per_cell.to_bits(),
                result.correlation_potential.get(0, 1).to_bits(),
            )
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}
