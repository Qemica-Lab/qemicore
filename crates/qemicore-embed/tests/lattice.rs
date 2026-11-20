//! The lattice model and its mean field against closed forms, and the
//! import of a downfolded Wannier model against the Wannier interpolation it
//! came from.

use qemicore_common::ctx::Ctx;
use qemicore_embed::lattice::{
    self, Boundary, Hopping, HubbardParameters, Interaction, Intersite, Lattice, Reduction,
    Settings,
};
use qemicore_wannier::interactions::{Coulomb, Interactions, Intersite as WannierIntersite, Kind};
use qemicore_wannier::interpolate::{self, SCHEMA, TightBinding};
use qemicore_wannier::model::{Basis, ErrorTerm, Hubbard, Model};

const PERIODIC: [Boundary; 3] = [Boundary::Periodic; 3];

fn chain(sites: usize, parameters: &HubbardParameters) -> Lattice {
    lattice::hubbard([sites, 1, 1], PERIODIC, parameters).expect("chain")
}

/// The band energy per site of a half-filled ring of `4m + 2` sites with
/// hopping one: `−4 / (L sin(π/L))`, the sum of `−2 cos k` over the filled
/// momenta in closed form.
fn ring_energy(sites: usize) -> f64 {
    -4.0 / (sites as f64 * (std::f64::consts::PI / sites as f64).sin())
}

/// Bands of the chain, the square and the cubic lattice are `−2t Σ cos k_d`
/// on the cluster's momenta, shifted by half a step across an antiperiodic
/// boundary.
#[test]
fn the_bands_are_the_cosine_bands_of_the_cluster() {
    let ctx = Ctx::new();
    let one = HubbardParameters::one_band(0.7, 0.0);
    for (cells, boundary) in [
        ([6, 1, 1], PERIODIC),
        (
            [4, 1, 1],
            [
                Boundary::Antiperiodic,
                Boundary::Periodic,
                Boundary::Periodic,
            ],
        ),
        ([3, 4, 1], PERIODIC),
        (
            [2, 3, 2],
            [
                Boundary::Periodic,
                Boundary::Antiperiodic,
                Boundary::Periodic,
            ],
        ),
    ] {
        let model = lattice::hubbard(cells, boundary, &one).expect("lattice");
        let bands = lattice::bands(&ctx, &model).expect("bands");
        assert_eq!(bands.kpoints.len(), cells[0] * cells[1] * cells[2]);
        for (k, levels) in bands.kpoints.iter().zip(&bands.eigenvalues) {
            let mut exact = 0.0;
            for d in 0..3 {
                // A ring of two sites has its one neighbour on both sides.
                if cells[d] > 1 {
                    exact -= 2.0 * 0.7 * (std::f64::consts::TAU * k[d]).cos();
                }
            }
            assert!((levels[0] - exact).abs() < 1e-13, "{cells:?} {k:?}");
        }
    }
}

/// The density of states integrates to one state per orbital and has the
/// second moment `2 t² z` of a lattice with `z` neighbours, both independent
/// of how the levels were found.
#[test]
fn the_density_of_states_has_its_norm_and_second_moment() {
    let ctx = Ctx::new();
    let model = lattice::hubbard(
        [12, 12, 1],
        PERIODIC,
        &HubbardParameters::one_band(1.0, 0.0),
    )
    .expect("square");
    let bands = lattice::bands(&ctx, &model).expect("bands");
    let broadening = 0.05;
    let points: i32 = 4001;
    let step = 12.0 / f64::from(points - 1);
    let energies: Vec<f64> = (0..points).map(|i| -6.0 + step * f64::from(i)).collect();
    let dos = bands.density_of_states(&energies, broadening).expect("dos");
    let (mut norm, mut second) = (0.0, 0.0);
    for (e, value) in energies.iter().zip(&dos) {
        norm += step * value;
        second += step * value * e * e;
    }
    assert!((norm - 1.0).abs() < 1e-8, "{norm}");
    // z = 4 neighbours; the Gaussian adds its own variance.
    assert!(
        (second - (4.0 + broadening * broadening)).abs() < 1e-6,
        "{second}"
    );
    assert!(bands.density_of_states(&energies, 0.0).is_err());
    assert_eq!(bands.levels().len(), 144);
}

/// Restricted Hartree–Fock of translation-invariant paramagnets in closed
/// form: the band energy plus `U/4` per site for one half-filled band, and
/// plus `U/2 + U′ − J/2` for two half-filled degenerate orbitals; the
/// one-band Fermi level sits at `U/2`.
#[test]
fn the_mean_field_matches_the_closed_forms_of_uniform_paramagnets() {
    let ctx = Ctx::new();
    let sites = 10;
    let u = 3.0;
    let one = lattice::run(
        &ctx,
        &chain(sites, &HubbardParameters::one_band(1.0, u)),
        Settings::default(),
    )
    .expect("one band");
    assert!((one.energy_per_cell - (ring_energy(sites) + 0.25 * u)).abs() < 1e-10);
    assert!((one.one_electron_energy - ring_energy(sites)).abs() < 1e-10);
    assert!((one.fermi_level - 0.5 * u).abs() < 1e-10);
    assert_eq!(one.pairs, 5);

    let two = HubbardParameters {
        orbitals: 2,
        hopping: 1.0,
        levels: Vec::new(),
        u: 3.0,
        u_prime: 1.8,
        j: 0.6,
        v: 0.0,
        electrons: 2.0,
    };
    let solved = lattice::run(&ctx, &chain(sites, &two), Settings::default()).expect("two");
    let exact = 2.0 * ring_energy(sites) + 0.5 * two.u + two.u_prime - 0.5 * two.j;
    assert!(
        (solved.energy_per_cell - exact).abs() < 1e-10,
        "{} vs {exact}",
        solved.energy_per_cell
    );
}

/// A hand-written Wannier model with boundary degeneracies, a full
/// interaction and typed error terms.
fn wannier_model(imaginary: f64) -> Model {
    let n = 2;
    let block = |values: [f64; 4]| -> Vec<[f64; 2]> { values.iter().map(|v| [*v, 0.0]).collect() };
    let mut forward = block([-0.20, 0.06, 0.02, -0.12]);
    let mut backward = block([-0.20, 0.02, 0.06, -0.12]);
    forward[1][1] = imaginary;
    backward[2][1] = -imaginary;
    // Vectors at ±2 sit on the Wigner–Seitz boundary of a mesh of four and
    // carry a degeneracy of two.
    let far = block([0.03, 0.0, 0.0, -0.01]);
    let tight_binding = TightBinding {
        schema: SCHEMA.into(),
        lattice: [[5.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
        mesh: [4, 1, 1],
        wannier: n,
        vectors: vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0], [2, 0, 0], [-2, 0, 0]],
        degeneracy: vec![1, 1, 1, 2, 2],
        hoppings: vec![
            block([-0.5, 0.1, 0.1, 0.3]),
            forward,
            backward,
            far.clone(),
            far,
        ],
        centres: vec![[0.0; 3], [2.5, 0.0, 0.0]],
        spreads: vec![1.0, 1.2],
        decay: Vec::new(),
        hermiticity: 0.0,
    };
    let interactions = Interactions {
        kind: Kind::Bare,
        wannier: n,
        density: vec![0.60, 0.35, 0.35, 0.55],
        density_finite_size: vec![0.0; 4],
        exchange: vec![0.60, 0.04, 0.04, 0.55],
        intersite: vec![WannierIntersite {
            vector: [1, 0, 0],
            values: vec![0.20, 0.25, 0.15, 0.18],
            finite_size: vec![0.0; 4],
        }],
        madelung: 0.0,
        supercell_volume: 8000.0,
        norm_defect: 0.0,
        imaginary: 0.0,
        screening: None,
        coulomb: Coulomb::Periodic,
        confinement: None,
    };
    let reduced = tight_binding.truncated(|r| r[0].abs() <= 1);
    Model {
        hubbard: Hubbard {
            energies: vec![-0.5, 0.3],
            u: Some(vec![0.60, 0.55]),
            nearest_distance: 2.5,
            kept_hoppings: 8,
            tight_binding: reduced,
            dropped_hopping_norm: 0.02,
            dropped_hopping_max: 0.03,
            dropped_interaction_max: Some(0.35),
            band_deviation: 0.03,
        },
        tight_binding,
        interactions: Some(interactions),
        filling: 2.0,
        centres: vec![[0.0; 3], [2.5, 0.0, 0.0]],
        spreads: vec![1.0, 1.2],
        localisation_converged: true,
        errors: vec![ErrorTerm {
            name: "downfolding.total",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: "not measured".into(),
        }],
        warnings: Vec::new(),
    }
}

/// A downfolded model becomes a lattice whose bands are the Wannier
/// interpolation at the cluster's k points — on the model's own mesh and on
/// a finer one — whose interaction is the model's, and which still carries
/// the model's error terms. The Hubbard reduction keeps `U_ii` alone.
#[test]
fn a_wannier_model_is_imported_with_its_bands_interactions_and_error_terms() {
    let ctx = Ctx::new();
    let model = wannier_model(0.0);
    for cells in [[4, 1, 1], [7, 1, 1]] {
        let imported = lattice::from_model(&model, cells, Reduction::Full).expect("lattice");
        let bands = lattice::bands(&ctx, &imported).expect("bands");
        let interpolated =
            interpolate::bands(&ctx, &model.tight_binding, &bands.kpoints).expect("interpolation");
        for (mine, theirs) in bands.eigenvalues.iter().zip(&interpolated) {
            for (a, b) in mine.iter().zip(theirs) {
                assert!((a - b).abs() < 1e-12, "{cells:?}: {a} vs {b}");
            }
        }
        assert_eq!(imported.interaction.density, vec![0.60, 0.35, 0.35, 0.55]);
        assert_eq!(
            imported.interaction.exchange[1].to_bits(),
            0.04_f64.to_bits()
        );
        // The reverse of the one inter-site table is completed by symmetry.
        assert_eq!(imported.interaction.intersite.len(), 2);
        let reverse = imported
            .interaction
            .intersite
            .iter()
            .find(|term| term.vector == [-1, 0, 0])
            .expect("reverse");
        assert_eq!(reverse.values, vec![0.20, 0.15, 0.25, 0.18]);
        assert_eq!(imported.inherited.len(), 1);
        assert_eq!(imported.inherited[0].name, "downfolding.total");
        assert_eq!(imported.electrons_per_cell.to_bits(), 2.0_f64.to_bits());
    }
    let reduced = lattice::from_model(&model, [4, 1, 1], Reduction::Hubbard).expect("reduced");
    assert_eq!(reduced.interaction.density, vec![0.60, 0.0, 0.0, 0.55]);
    assert!(reduced.interaction.intersite.is_empty());
    assert_eq!(reduced.hoppings.len(), 3);
    assert!(reduced.notes.iter().any(|note| note.contains("Hubbard")));

    let complex =
        lattice::from_model(&wannier_model(0.01), [4, 1, 1], Reduction::Full).unwrap_err();
    assert_eq!(complex.code(), "UNSUPPORTED", "{complex}");
    assert!(complex.to_string().contains("complex"), "{complex}");
    let mut bare = model.clone();
    bare.interactions = None;
    let free = lattice::from_model(&bare, [4, 1, 1], Reduction::Full).expect("free");
    assert!(free.interaction.density.iter().all(|v| *v == 0.0));
    assert!(
        free.notes
            .iter()
            .any(|note| note.contains("non-interacting"))
    );
}

/// What a determinant cannot describe, and what is not a Hamiltonian, is
/// refused by name.
#[test]
fn open_shells_odd_counts_and_malformed_models_are_refused() {
    let ctx = Ctx::new();
    let half = HubbardParameters::one_band(1.0, 2.0);
    // Five electrons on five sites.
    let odd = lattice::run(&ctx, &chain(5, &half), Settings::default()).unwrap_err();
    assert_eq!(odd.code(), "UNSUPPORTED", "{odd}");
    assert!(odd.to_string().contains("5 electrons"), "{odd}");
    // Eight sites, periodic: the Fermi level is degenerate.
    let open = lattice::run(&ctx, &chain(8, &half), Settings::default()).unwrap_err();
    assert_eq!(open.code(), "UNSUPPORTED", "{open}");
    assert!(open.to_string().contains("open-shell"), "{open}");
    // The same eight sites close with an antiperiodic boundary.
    let twisted = [
        Boundary::Antiperiodic,
        Boundary::Periodic,
        Boundary::Periodic,
    ];
    lattice::run(
        &ctx,
        &lattice::hubbard([8, 1, 1], twisted, &half).expect("lattice"),
        Settings::default(),
    )
    .expect("closed");

    let good = chain(6, &half);
    let mut skew = good.clone();
    skew.hoppings[1].matrix[0] = 0.3;
    assert_eq!(skew.validate().unwrap_err().code(), "INVALID_INPUT");
    let mut alone = good.clone();
    alone.hoppings.push(Hopping {
        vector: [2, 0, 0],
        matrix: vec![0.1],
    });
    assert_eq!(alone.validate().unwrap_err().code(), "INVALID_INPUT");
    let mut image = good.clone();
    image.interaction.intersite = vec![
        Intersite {
            vector: [6, 0, 0],
            values: vec![0.1],
        },
        Intersite {
            vector: [-6, 0, 0],
            values: vec![0.1],
        },
    ];
    let error = image.validate().unwrap_err();
    assert!(error.to_string().contains("periodic image"), "{error}");
    let mut overfull = good.clone();
    overfull.electrons_per_cell = 2.5;
    assert_eq!(overfull.validate().unwrap_err().code(), "INVALID_INPUT");
    let mut ragged = good.clone();
    ragged.interaction = Interaction::none(2);
    assert_eq!(ragged.validate().unwrap_err().code(), "INVALID_INPUT");
    let wide = lattice::hubbard([4096, 1, 1], PERIODIC, &half).unwrap_err();
    assert_eq!(wide.code(), "UNSUPPORTED", "{wide}");
    let many = HubbardParameters {
        orbitals: 17,
        ..half.clone()
    };
    assert_eq!(
        lattice::hubbard([2, 1, 1], PERIODIC, &many)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let levels = HubbardParameters {
        levels: vec![0.0, 1.0],
        ..half.clone()
    };
    assert_eq!(
        lattice::hubbard([6, 1, 1], PERIODIC, &levels)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    for settings in [
        Settings {
            convergence: 0.0,
            ..Settings::default()
        },
        Settings {
            max_iterations: 0,
            ..Settings::default()
        },
        Settings {
            mixing: 1.5,
            ..Settings::default()
        },
    ] {
        assert_eq!(
            lattice::run(&ctx, &good, settings).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        lattice::run(&cancelled, &good, Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
