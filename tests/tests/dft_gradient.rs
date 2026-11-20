//! How large is the grid response a DFT analytic gradient neglects?
//!
//! The exchange-correlation gradient has three parts: the basis functions move
//! with their atoms, the atom-centred **grid points** move with them, and the
//! Becke **weights** depend on every nuclear position through the fuzzy-Voronoi
//! partition. `qemicore_dft::xc::XcIntegrator::gradient` computes the first and
//! not the other two.
//!
//! Neglecting the grid response is common in production codes and is an
//! approximation with a consequence: the gradient stops being the exact
//! derivative of the energy the program computes, so an optimization can
//! converge to a point where the reported gradient vanishes and the energy is
//! not stationary.
//!
//! # The measurement
//!
//! Water/STO-3G/SVWN, the whole gradient assembled from the terms that exist,
//! against a finite difference with the grid rebuilt at every displacement:
//!
//! ```text
//! grid     points   basis term alone   with the grid response
//! coarse    ~6700       1.4e-4              1.4e-7
//! medium                7.7e-7              1.5e-7
//! fine                  2.6e-7              1.5e-7
//! ```
//!
//! **The neglect is grid-quality dependent, and that is the finding.** On the
//! default medium grid the assembled gradient is good to `7.7e-7` — essentially
//! the `1e-6` the Hartree–Fock analytic gradient reaches. On a coarse grid it is
//! `1.4e-4`, which is two orders above any geometry-optimization convergence
//! criterion and would quietly stop an optimization at the wrong structure.
//!
//! A user choosing `--grid coarse` for speed would not expect it to change the
//! *correctness* of a gradient, only its cost. That asymmetry is why the
//! workflow kept DFT on finite differences while only the basis term existed,
//! and why the grid response was worth implementing rather than documenting
//! away. It exists now — the points translating with their owners and the
//! Becke weights differentiated by dual numbers — and with it the assembled
//! gradient meets the finite difference at `1.4e-7` on every grid, the
//! finite-difference floor itself, so the workflow dispatches a functional of
//! the density alone on a closed shell to the analytic path.
//!
//! The falling sequence — `1.4e-4`, `7.7e-7`, `2.6e-7` — is itself evidence the
//! gap is genuine grid response rather than a bug: a missing term would not
//! converge as the grid improves.
//!
//! This file lives here rather than in `qemicore-scf` for the reason
//! `numerical.rs` already records: `qemicore-dft` sits *above* `qemicore-scf` in
//! the layering, so a DFT-capable gradient cannot be written there at all.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_ints::gradient::{OneElectron, one_electron, two_electron_scaled};
use qemicore_mol::Molecule;
use qemicore_mol::io::Format;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::grad::numerical::{DEFAULT_STEP, numerical_gradient};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::dense::Matrix;

fn water() -> Molecule {
    qemicore_mol::io::parse(
        "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
        Format::Xyz,
        0,
        1,
    )
    .expect("mol")
}

fn functional(name: &str) -> Box<dyn Functional> {
    match name {
        "SVWN" => Box::new(Svwn),
        "PBE" => Box::new(qemicore_dft::functional::pbe::Pbe),
        "B3LYP" => Box::new(qemicore_dft::functional::b3lyp::B3lyp),
        other => panic!("no functional {other}"),
    }
}

fn xc_for(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    name: &str,
    settings: GridSettings,
) -> XcContribution {
    XcContribution::new(ctx, mol, basis, functional(name), settings).expect("xc")
}

/// **The measurement.** Basis-term XC gradient against the true derivative.
///
/// The whole SVWN gradient is assembled from the pieces that exist — the
/// Hartree–Fock terms plus the basis-only XC term — and compared against a
/// finite difference of the SVWN energy with the grid rebuilt at every
/// displacement. The difference *is* the grid response.
///
/// The assertion is deliberately loose. This is not a correctness gate on the
/// DFT gradient; it is a measurement that puts a number on what is missing, and
/// a tight bound would be asserting the approximation is good rather than
/// finding out.
#[test]
fn the_grid_response_is_measured() {
    // Each bound sits a little above its measured value, so a regression that
    // made the neglect worse fails rather than passing quietly — and so that
    // improving the grid response (which is the point of implementing it) fails
    // too, as a prompt to update the table rather than leave it stale.
    for (label, settings, bound) in [
        ("coarse", GridSettings::coarse(), 3e-4),
        ("medium", GridSettings::medium(), 2e-6),
        ("fine", GridSettings::fine(), 1e-6),
    ] {
        measure(label, "SVWN", settings, Some(bound));
    }
}

/// One grid quality's worth of the measurement above.
fn measure(label: &str, name: &str, settings: GridSettings, bound: Option<f64>) {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = xc_for(&ctx, &mol, &basis, name, settings);

    let converged = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine,
        ScfSettings::default(),
        Some(&xc),
    )
    .expect("scf");

    // One spin's density: the closed-shell driver carries the spin-summed total.
    let nbf = basis.n_functions();
    let mut half = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            half.set(mu, nu, 0.5 * converged.density.get(mu, nu));
        }
    }
    let terms = xc
        .gradient_terms(&ctx, &basis, &half, &half)
        .expect("xc gradient");
    let xc_term = terms.basis.clone();
    let xc_full = terms.total();

    let numerical = numerical_gradient(&ctx, &mol, DEFAULT_STEP, &|ctx: &Ctx, moved: &Molecule| {
        let basis = BasisSet::build("STO-3G", moved)?;
        // Rebuilt at every displacement, grid included — the point
        // `numerical.rs` makes at length about holding a grid fixed.
        let xc = xc_for(ctx, moved, &basis, name, settings);
        Ok(rhf::run_with(
            ctx,
            moved,
            &basis,
            &MdEngine,
            ScfSettings::default(),
            Some(&xc),
        )?
        .energy_total)
    })
    .expect("numerical");

    let largest_xc = xc_term
        .iter()
        .flat_map(|t| t.iter())
        .fold(0.0_f64, |a, c| a.max(c.abs()));
    let largest_total = numerical
        .components
        .iter()
        .flat_map(|t| t.iter())
        .fold(0.0_f64, |a, c| a.max(c.abs()));

    // The XC term is a real contribution, not a rounding artefact: if the basis
    // term were not being accumulated at all this would be ~0 and everything
    // downstream would look plausible.
    assert!(
        largest_xc > 1e-3,
        "the XC gradient term is {largest_xc:.3e}, too small to be the real \
         contribution — the basis term is probably not accumulating"
    );
    assert!(largest_total > 1e-3, "the fixture exercises nothing");

    // ---- the measurement -------------------------------------------------
    //
    // Assemble the whole SVWN gradient from the pieces that exist, and compare
    // against the true derivative. The difference IS the grid response.
    let w = qemicore_scf::grad::analytic::energy_weighted_density(&converged);
    let kinetic = one_electron(&ctx, &mol, &basis, OneElectron::Kinetic, &converged.density)
        .expect("kinetic");
    let nuclear = one_electron(
        &ctx,
        &mol,
        &basis,
        OneElectron::NuclearAttraction,
        &converged.density,
    )
    .expect("nuclear");
    let overlap = one_electron(&ctx, &mol, &basis, OneElectron::Overlap, &w).expect("overlap");
    // SVWN carries no exact exchange, so the two-electron term is Coulomb only.
    let coulomb =
        two_electron_scaled(&ctx, &basis, &half, &half, xc.exact_exchange()).expect("coulomb");
    let repulsion = mol.nuclear_repulsion_gradient().expect("repulsion");

    let mut worst: f64 = 0.0;
    let mut worst_full: f64 = 0.0;
    for atom in 0..mol.len() {
        for axis in 0..3 {
            let common = kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                + coulomb[atom][axis]
                + repulsion[atom][axis];
            let assembled = common + xc_term[atom][axis];
            let full = common + xc_full[atom][axis];
            worst = worst.max((assembled - numerical.components[atom][axis]).abs());
            worst_full = worst_full.max((full - numerical.components[atom][axis]).abs());
        }
    }
    report(label, bound, worst, worst_full, largest_total);
}

/// The two gaps, printed and held: the basis term alone against the table,
/// the full gradient against the finite-difference floor.
fn report(label: &str, bound: Option<f64>, worst: f64, worst_full: f64, largest_total: f64) {
    eprintln!(
        "{label}: basis-only gap {worst:.3e}, with the grid response {worst_full:.3e} \
         (largest gradient component {largest_total:.3e})"
    );

    // With the grid response the assembled gradient is the derivative of the
    // energy this program computes, and the finite difference is the only
    // thing left between them: a few parts in 10^7, whatever the grid.
    assert!(
        worst_full < 1e-6,
        "{label}: with the grid response the SVWN gradient still misses the true one \
         by {worst_full:.3e}; a grid term is wrong"
    );
    assert!(
        worst_full <= worst,
        "{label}: adding the grid response made the gradient worse ({worst:.3e} -> \
         {worst_full:.3e})"
    );
    if let Some(bound) = bound {
        assert!(
            worst < bound,
            "{label}: the basis-only SVWN gradient misses the true one by {worst:.3e}, \
             above the {bound:.0e} this grid measured at. Either a term is wrong, or \
             the table in the module docs is stale"
        );
    }
}

/// **An unrestricted reference is exact too.** The hydroxyl radical, a
/// doublet, with SVWN: the same assembly with the two spin densities where
/// the closed shell had one halved, against the finite difference of the UHF
/// energy with the grid rebuilt at every displacement.
///
/// SVWN and not PBE, and the reason is the oracle rather than the gradient. A
/// radical with a GGA converges to a solution that moves by parts in `10^9`
/// between displaced geometries, and a central difference divides that by
/// `2h`: the measured gap for OH/PBE is `4.8e-6` at a step of `1e-3`, `3.2e-8`
/// at `3e-4` and `4.5e-5` at `1e-4` — noise, not a term, because it does not
/// fall as the step falls. The GGA terms on a spin-polarized density are held
/// instead by `the_gradient_is_exact_at_a_fixed_density`, where no SCF sits
/// between the formula and the derivative it claims to be.
#[test]
fn an_open_shell_gradient_is_exact() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse("2\n\nO 0 0 0\nH 0 0 0.97\n", Format::Xyz, 0, 2).expect("OH");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let settings = GridSettings::medium();
    let xc = xc_for(&ctx, &mol, &basis, "SVWN", settings);
    let converged = uhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine,
        ScfSettings::default(),
        Some(&xc),
    )
    .expect("uhf");
    let (alpha, beta) = (&converged.alpha.density, &converged.beta.density);
    let nbf = basis.n_functions();
    let mut total = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            total.set(mu, nu, alpha.get(mu, nu) + beta.get(mu, nu));
        }
    }
    let xc_full = xc.gradient(&ctx, &basis, alpha, beta).expect("xc gradient");
    let w = qemicore_scf::grad::analytic::energy_weighted_density_unrestricted(&converged);
    let kinetic = one_electron(&ctx, &mol, &basis, OneElectron::Kinetic, &total).expect("kinetic");
    let nuclear =
        one_electron(&ctx, &mol, &basis, OneElectron::NuclearAttraction, &total).expect("nuclear");
    let overlap = one_electron(&ctx, &mol, &basis, OneElectron::Overlap, &w).expect("overlap");
    let coulomb =
        two_electron_scaled(&ctx, &basis, alpha, beta, xc.exact_exchange()).expect("coulomb");
    let repulsion = mol.nuclear_repulsion_gradient().expect("repulsion");
    let numerical = numerical_gradient(&ctx, &mol, 1e-4, &|ctx: &Ctx, moved: &Molecule| {
        let basis = BasisSet::build("STO-3G", moved)?;
        let xc = xc_for(ctx, moved, &basis, "SVWN", settings);
        Ok(uhf::run_with(
            ctx,
            moved,
            &basis,
            &MdEngine,
            ScfSettings::default(),
            Some(&xc),
        )?
        .energy_total)
    })
    .expect("numerical");
    let mut worst: f64 = 0.0;
    for atom in 0..mol.len() {
        for axis in 0..3 {
            let full = kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                + coulomb[atom][axis]
                + xc_full[atom][axis]
                + repulsion[atom][axis];
            worst = worst.max((full - numerical.components[atom][axis]).abs());
        }
    }
    eprintln!("OH/SVWN unrestricted: gap {worst:.3e}");
    assert!(
        worst < 1e-7,
        "OH/SVWN: the unrestricted gradient misses the true one by {worst:.3e}"
    );
}

/// **The exchange-correlation gradient is exact, with no SCF in the way.**
///
/// An arbitrary spin-polarized density, the same numbers at every geometry,
/// and the nuclei moved: what changes is the basis functions and the grid,
/// which is exactly what the gradient claims to differentiate. Nothing sits
/// between the formula and its finite difference, so the tolerance is the
/// difference's own truncation error rather than a converged solution's
/// stability — and every term is exercised at once on a density where
/// `∇ρ_α ≠ ∇ρ_β`, so the cross-spin `σ_αβ` term cannot cancel: the LDA term,
/// the GGA terms that contract the basis Hessians, and the grid response.
#[test]
fn the_gradient_is_exact_at_a_fixed_density() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse("2\n\nO 0 0 0\nH 0 0 0.97\n", Format::Xyz, 0, 2).expect("OH");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let nbf = basis.n_functions();
    let mut alpha = Matrix::zeros(nbf, nbf);
    let mut beta = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..=mu {
            #[allow(clippy::cast_precision_loss, reason = "small basis indices")]
            let (m, n) = (mu as f64, nu as f64);
            let a = 0.30 / (1.0 + (m - n).abs());
            let b = 0.18 / (1.0 + (m + n) * 0.3);
            alpha.set(mu, nu, a);
            alpha.set(nu, mu, a);
            beta.set(mu, nu, b);
            beta.set(nu, mu, b);
        }
    }
    for name in ["SVWN", "PBE", "B3LYP"] {
        let settings = GridSettings::medium();
        let xc = xc_for(&ctx, &mol, &basis, name, settings);
        let analytic = xc.gradient(&ctx, &basis, &alpha, &beta).expect("gradient");
        let numerical = numerical_gradient(&ctx, &mol, 1e-4, &|ctx: &Ctx, moved: &Molecule| {
            let basis = BasisSet::build("STO-3G", moved)?;
            let xc = xc_for(ctx, moved, &basis, name, settings);
            xc.evaluate_energy(ctx, &alpha, &beta)
        })
        .expect("numerical");
        let mut worst: f64 = 0.0;
        for (atom, triple) in analytic.iter().enumerate() {
            for (axis, &component) in triple.iter().enumerate() {
                worst = worst.max((component - numerical.components[atom][axis]).abs());
            }
        }
        eprintln!("fixed density, {name}: gap {worst:.3e}");
        assert!(
            worst < 1e-8,
            "{name}: the XC gradient misses its own derivative by {worst:.3e}"
        );
    }
}

/// **A functional reading `∇ρ` is exact too.** The `v_σ ∂σ/∂R` term
/// contracts the second derivatives of the basis functions; with it, and the
/// grid response, PBE and the hybrid B3LYP (its share of exact exchange in the
/// two-electron term) meet the finite difference at the same floor as SVWN.
#[test]
fn a_gga_and_a_hybrid_gradient_are_exact() {
    for name in ["PBE", "B3LYP"] {
        measure(name, name, GridSettings::medium(), None);
    }
}
