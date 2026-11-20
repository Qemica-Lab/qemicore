//! The research learned basis against its committed weights: refit bit for
//! bit, the optimiser deterministic and variational on H2, the learned
//! scales reproducing their committed energy above the per-molecule optimum,
//! and refusal outside H, C, N, O, STO-3G and neutral closed shells.

use qemicore_ai::model;
use qemicore_ai::research::basis::{self, ResearchBasis, ShellKind};
use qemicore_ai::research::{self, refused_molecules, training_molecules};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;

fn family(name: &str, scale: f64) -> (String, Molecule) {
    training_molecules(scale)
        .expect("molecules")
        .into_iter()
        .find(|(n, _)| n.split('@').next() == Some(name))
        .expect("molecule")
}

#[test]
fn the_committed_weights_refit_bit_for_bit() {
    let ctx = Ctx::new();
    let provider = ResearchBasis::committed(&ctx).expect("weights");
    for kind in &provider.model().kinds {
        let refit = basis::fit(&ctx, kind.kind, &kind.examples).expect("fit");
        assert_eq!(
            serde_json::to_string(&refit).unwrap(),
            serde_json::to_string(&kind.regressor).unwrap(),
            "{}",
            kind.kind.name()
        );
    }
    let resealed = model::seal(provider.model(), basis::SCHEMA).expect("seal");
    assert_eq!(resealed, basis::COMMITTED);
}

#[test]
fn every_example_is_an_optimum_minus_its_element_mean() {
    let ctx = Ctx::new();
    let provider = ResearchBasis::committed(&ctx).expect("weights");
    let m = provider.model();
    let kinds: Vec<ShellKind> = m.kinds.iter().map(|k| k.kind).collect();
    assert_eq!(kinds, ShellKind::ALL);
    for kind in &m.kinds {
        for example in &kind.examples {
            let (group, rest) = example.id.split_once('#').expect("id");
            let shell: usize = rest.split(':').nth(1).unwrap().parse().unwrap();
            let optimum = m.optima.iter().find(|o| o.id == group).expect("optimum");
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let z = example.features[0] as u32;
            let mean = kind.means.iter().find(|(e, _)| *e == z).unwrap().1;
            // The target was formed as optimum − mean: adding the mean back
            // is exact to one rounding.
            assert!(
                (example.target + mean - optimum.log_scales[shell]).abs() < 1e-15,
                "{}",
                example.id
            );
        }
        // The means are those of the training side: the residuals there
        // average to zero per element.
        for (z, _) in &kind.means {
            let residuals: Vec<f64> = kind
                .examples
                .iter()
                .filter(|e| kind.regressor.split.training.contains(&e.group))
                .filter(|e| (e.features[0] - f64::from(*z)).abs() < 0.5)
                .map(|e| e.target)
                .collect();
            let mean = residuals.iter().sum::<f64>() / residuals.len() as f64;
            assert!(mean.abs() < 1e-12, "{} Z={z}: {mean}", kind.kind.name());
        }
    }
    for optimum in &m.optima {
        assert!(optimum.energy <= optimum.standard_energy, "{}", optimum.id);
        assert!(
            optimum.gradient < 1e-5,
            "{}: {}",
            optimum.id,
            optimum.gradient
        );
    }
}

#[test]
fn the_card_states_the_six_things() {
    let ctx = Ctx::new();
    let provider = ResearchBasis::committed(&ctx).expect("weights");
    let card = provider.card();
    let (_, hash): (basis::BasisModel, String) =
        model::open(basis::COMMITTED, basis::SCHEMA).expect("open");
    assert_eq!(card.weights_hash, hash);
    assert!(card.training_data.starts_with("research track"));
    assert!(card.training_data.contains("recovered"));
    assert!(card.out_of_distribution.contains("3 of 3 probes refused"));
    assert!(!card.validity_domain.is_empty() && !card.fallback_conditions.is_empty());
    assert!(card.deterministic_default.contains("STO-3G"));
}

#[test]
fn the_optimiser_is_deterministic_and_variational_on_h2() {
    let ctx = Ctx::new();
    let (id, h2) = family("H2", 1.1);
    let first = basis::optimise(&ctx, &id, &h2).expect("optimise");
    let second = basis::optimise(&ctx, &id, &h2).expect("optimise");
    assert_eq!(
        serde_json::to_string(&first).unwrap(),
        serde_json::to_string(&second).unwrap()
    );
    assert!(first.gradient < basis::GRADIENT_TOLERANCE);
    assert!(first.energy < first.standard_energy - 1e-6, "{first:?}");
    // The two H shells are equivalent: one factor, to the optimiser's
    // precision.
    assert!((first.log_scales[0] - first.log_scales[1]).abs() < 1e-4);
    // Re-evaluated from SAD, the optimum's energy is the one recorded.
    let again = basis::energy(&ctx, &h2, &first.log_scales).expect("energy");
    assert!((again - first.energy).abs() < 1e-10);
    // The form never changes the function count.
    let reference = BasisSet::build(research::BASIS, &h2).unwrap();
    let scaled = basis::scaled(&reference, &first.log_scales).unwrap();
    assert_eq!(scaled.n_functions(), reference.n_functions());
    assert_eq!(scaled.name, basis::SCALED_NAME);
}

#[test]
fn learned_scales_reproduce_their_committed_energy_above_the_optimum() {
    let ctx = Ctx::new();
    let provider = ResearchBasis::committed(&ctx).expect("weights");
    let (id, water) = family("H2O", 1.05);
    let row = provider
        .model()
        .benchmark
        .iter()
        .find(|c| c.id == id)
        .expect("benchmark row");
    let (scaled, prediction) = provider.basis(&water).expect("basis");
    let reference = BasisSet::build(research::BASIS, &water).unwrap();
    assert_eq!(scaled.n_functions(), reference.n_functions());
    let learned = basis::energy(&ctx, &water, &prediction.log_scales).expect("energy");
    assert!(
        (learned - row.learned).abs() < 1e-9,
        "{learned} {}",
        row.learned
    );
    // Variational within the form: never below the per-molecule optimum.
    assert!(learned >= row.optimum - 1e-8, "{learned} {}", row.optimum);
    assert!(row.optimum <= row.standard && row.larger < row.optimum);
}

#[test]
fn outside_the_training_set_it_refuses() {
    let ctx = Ctx::new();
    let provider = ResearchBasis::committed(&ctx).expect("weights");
    for (name, mol) in refused_molecules().expect("probes") {
        let error = provider.basis(&mol).expect_err(&name);
        assert!(
            matches!(error, QError::Unsupported { .. }),
            "{name}: {error:?}"
        );
        assert!(basis::optimise(&ctx, &name, &mol).is_err(), "{name}");
    }
    let (_, water) = family("H2O", 1.0);
    let error = provider.basis_for(&water, "6-31G").expect_err("6-31G");
    assert!(matches!(error, QError::Unsupported { .. }));
    assert!(provider.basis_for(&water, "sto-3g").is_ok());
}
