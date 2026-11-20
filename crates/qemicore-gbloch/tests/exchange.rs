//! The exchange energy against the k-mesh.
//!
//! Without the Madelung term the `q = 0` sample of an integrable `1/q²`
//! singularity is simply missing and the exchange energy converges as the
//! inverse linear size of the mesh. The term restores it; what is left
//! converges as the inverse number of k-points. Both columns are printed, and
//! the test holds the corrected steps well below the uncorrected ones.

mod common;

use common::*;
use qemicore_gbloch::Settings;

#[test]
fn the_madelung_term_makes_exchange_converge_with_the_mesh() {
    let settings = Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        ..Settings::default()
    };
    let electrons = 4.0;
    let mut rows = Vec::new();
    for n in 1..=3_u32 {
        let r = energy_per_cell(SKEW, &h2_he(), [1, 1, 1], [n; 3], "STO-3G", &settings);
        let bare = r.energy_exchange + 0.5 * r.madelung * electrons;
        println!(
            "{n}x{n}x{n}: E {:.8}  E_x {:.8}  without the Madelung term {bare:.8}  ξ {:.6}  gap {:.4}",
            r.energy_total, r.energy_exchange, r.madelung, r.gap
        );
        // A cube of the same volume has ξ = 2.837297/L; a skew cell is close.
        let cube = 2.837_297 / (f64::from(n) * (4.5_f64 * 5.0 * 5.5).cbrt());
        assert!(
            (r.madelung / cube - 1.0).abs() < 0.05,
            "ξ = {} against {cube}",
            r.madelung
        );
        rows.push((r.energy_exchange, bare));
    }
    for step in 0..2 {
        let corrected = (rows[step + 1].0 - rows[step].0).abs();
        let bare = (rows[step + 1].1 - rows[step].1).abs();
        println!(
            "step {}: corrected {corrected:.2e}, uncorrected {bare:.2e}",
            step + 1
        );
        assert!(
            corrected < 0.2 * bare,
            "the Madelung term does not help at step {step}"
        );
    }
}
