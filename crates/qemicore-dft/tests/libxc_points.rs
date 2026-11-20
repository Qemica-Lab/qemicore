//! The PW92-based functionals against libxc, point by point.
//!
//! qemicore's PW92 is libxc's `LDA_C_PW_MOD`: the 1992 fit with the extra
//! digits of Perdew's own PBE code. libxc builds `GGA_C_PBE`, `MGGA_C_SCAN`
//! and `HYB_MGGA_XC_WB97M_V` on that set too, and PySCF evaluates those
//! through libxc, so a PySCF comparison of any of them is a comparison with
//! the same local correlation. The values in `libxc_points/reference.rs` are
//! libxc 7.0.0's, through PySCF 2.13.0 (`libxc_points/README.md`), at ten
//! points spanning the density tail to a core, closed shell to nearly fully
//! polarised, and zero to strong gradients.
//!
//! The paper's own constants (`LDA_C_PW`) are in the fixture as well, and the
//! last test checks that qemicore is *not* that set: the two differ by about
//! `1e-5` of the energy, five orders of magnitude above the agreement here.
//!
//! VWN5 is libxc's `LDA_C_VWN` and VWN-RPA its `LDA_C_VWN_RPA`; B3LYP and
//! B3LYP-G are `B3LYP5` and `B3LYPG` (`libxc_points/vwn.rs`). The two B3LYPs
//! differ only in that local correlation, and the last test pins that they are
//! not interchangeable.
//!
//! PZ81 is libxc's `LDA_C_PZ` (the 1981 paper's printed constants, not the
//! continuity-adjusted `LDA_C_PZ_MOD`) and P86 its `GGA_C_P86`, the 1986
//! gradient correction on that local part (`libxc_points/p86.rs`).
//!
//! r²SCAN and its hybrids are libxc's `MGGA_X_R2SCAN`, `MGGA_C_R2SCAN`,
//! `R2SCANH`, `R2SCAN0` and `R2SCAN50` (`libxc_points/r2scan.rs`), at
//! thirty-eight points of their own that reach down to `n = 1e-8` at reduced
//! gradients up to sixty.
//!
//! PBE, PBE0, SCAN and ωB97M-V's semilocal part agree with libxc to rounding
//! everywhere. SCAN correlation does so because its four gradient-term
//! constants are libxc's rather than the digits the SCAN paper prints (see
//! the test); `OFF_POINTS` are twelve further points chosen for it.

// Generated numbers; formatting would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "libxc_points/reference.rs"]
mod reference;

// Generated numbers, as above (`libxc_points/README.md`, `gen_vwn.py`).
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "libxc_points/vwn.rs"]
mod vwn;

// Generated numbers, as above (`libxc_points/README.md`, `gen_p86.py`).
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "libxc_points/p86.rs"]
mod p86;

// Generated numbers, as above (`libxc_points/README.md`, `gen_r2scan.py`).
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "libxc_points/r2scan.rs"]
mod r2scan;

// Generated numbers, as above (`libxc_points/README.md`, `gen_b97.py`).
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::excessive_precision)]
#[path = "libxc_points/b97.rs"]
mod b97;

use qemicore_dft::functional::b3lyp::{B3lyp, B3lypG};
use qemicore_dft::functional::b97m_v::{B97mD4, B97mV};
use qemicore_dft::functional::kinetic::Kinetic;
use qemicore_dft::functional::lda::{
    Pw92Correlation, Pz81Correlation, VwnCorrelation, VwnRpaCorrelation,
};
use qemicore_dft::functional::mixture::Mixture;
use qemicore_dft::functional::p86::{P86, P86Gradient};
use qemicore_dft::functional::pbe::{Pbe, Pbe0, PbeCorrelation, PbeExchange};
use qemicore_dft::functional::r2scan::{
    R2scan, R2scan0, R2scan50, R2scanCorrelation, R2scanExchange, R2scanh,
};
use qemicore_dft::functional::scan::{Scan, ScanCorrelation, ScanExchange};
use qemicore_dft::functional::wb97m_v::Wb97mV;
use qemicore_dft::functional::wb97x_v::{Wb97xD4, Wb97xV};
use qemicore_dft::functional::{Density, Functional};

fn point(row: &[f64; 7]) -> (Density, Kinetic) {
    (
        Density {
            rho_alpha: row[0],
            rho_beta: row[1],
            sigma_aa: row[2],
            sigma_ab: row[3],
            sigma_bb: row[4],
        },
        Kinetic {
            tau_alpha: row[5],
            tau_beta: row[6],
        },
    )
}

/// qemicore's energy density and seven first derivatives, in the fixture's
/// order. libxc's `v_sigma_ab` is the derivative with respect to
/// `∇ρ_α·∇ρ_β`, the same variable as qemicore's.
fn evaluate(functional: &dyn Functional, row: &[f64; 7]) -> [f64; 8] {
    let (density, kinetic) = point(row);
    let meta = functional.evaluate_kinetic(&density, &kinetic);
    let v = meta.value;
    [
        v.e,
        v.v_rho_alpha,
        v.v_rho_beta,
        v.v_sigma_aa,
        v.v_sigma_ab,
        v.v_sigma_bb,
        meta.v_tau_alpha,
        meta.v_tau_beta,
    ]
}

/// Relative agreement, with an absolute floor for derivatives that vanish.
fn agrees(got: f64, want: f64, relative: f64) -> bool {
    (got - want).abs() <= relative * want.abs().max(1e-6)
}

const FIELDS: [&str; 8] = [
    "e",
    "v_rho_a",
    "v_rho_b",
    "v_sigma_aa",
    "v_sigma_ab",
    "v_sigma_bb",
    "v_tau_a",
    "v_tau_b",
];

fn check(functional: &dyn Functional, reference: &[[f64; 8]; 10], relative: f64) {
    check_at(
        functional,
        &reference::POINTS,
        reference,
        relative,
        relative,
    );
}

/// The energy density within `energy` of libxc's, relatively, and each
/// derivative within `derivative`; returns the two worst differences.
fn check_at(
    functional: &dyn Functional,
    points: &[[f64; 7]],
    reference: &[[f64; 8]],
    energy: f64,
    derivative: f64,
) -> (f64, f64) {
    assert_eq!(points.len(), reference.len());
    let (mut worst_energy, mut worst_derivative) = (0.0_f64, 0.0_f64);
    let mut failures = Vec::new();
    for (row, want) in points.iter().zip(reference) {
        let got = evaluate(functional, row);
        for (index, (field, (&g, &w))) in FIELDS.iter().zip(got.iter().zip(want)).enumerate() {
            // At an exactly zero gradient PBE reports `∂e/∂σ = 0` by
            // convention (the derivative multiplies `∇ρ`, which is zero),
            // where libxc reports the limit. Neither is used.
            if (3..6).contains(&index) && row[2] == 0.0 && row[4] == 0.0 {
                continue;
            }
            let difference = (g - w).abs() / w.abs().max(1e-6);
            let relative = if index == 0 {
                worst_energy = worst_energy.max(difference);
                energy
            } else {
                worst_derivative = worst_derivative.max(difference);
                derivative
            };
            if !agrees(g, w, relative) {
                failures.push(format!(
                    "{field} at {row:?}: qemicore {g:.15e}, libxc {w:.15e}"
                ));
            }
        }
    }
    println!(
        "{}: worst relative difference {:.2e} (energy {worst_energy:.2e})",
        functional.name(),
        worst_energy.max(worst_derivative)
    );
    assert!(
        failures.is_empty(),
        "{}:\n{}",
        functional.name(),
        failures.join("\n")
    );
    (worst_energy, worst_derivative)
}

#[test]
fn pw92_is_libxc_lda_c_pw_mod() {
    check(&Pw92Correlation, &reference::PW92, 1e-11);
}

#[test]
fn pbe_components_are_libxc_pbe() {
    check(&PbeExchange, &reference::PBEX, 1e-11);
    check(&PbeCorrelation, &reference::PBEC, 1e-10);
    check(&Pbe, &reference::PBE, 1e-10);
    // libxc's PBEH carries the semilocal three quarters of exchange only.
    check(&Pbe0, &reference::PBE0, 1e-10);
}

/// SCAN exchange is libxc's to rounding. SCAN correlation's local part is
/// checked where it is all there is: at zero gradient and `α = 1` the gradient
/// and `α = 0` terms vanish identically and what is left is the PW92 LSDA.
#[test]
fn scan_exchange_and_scan_correlations_lsda_are_libxcs() {
    check(&ScanExchange, &reference::SCANX, 1e-10);
    let mut worst = 0.0_f64;
    for (row, want) in reference::UEG_POINTS.iter().zip(&reference::SCANC_UEG) {
        let got = evaluate(&ScanCorrelation, row);
        let got = [got[0], got[1], got[2], got[6], got[7]];
        for (&g, &w) in got.iter().zip(want) {
            worst = worst.max((g - w).abs() / w.abs().max(1e-6));
            assert!(
                agrees(g, w, 1e-11),
                "SCANc at {row:?}: qemicore {got:?}, libxc {want:?}"
            );
        }
    }
    println!("SCANc at the uniform gas: worst relative difference {worst:.2e}");
}

/// Away from the uniform gas SCAN correlation is libxc's too: the gradient
/// terms take libxc's `γ = (1 − ln 2)/π²`, `β(0) = 0.06672455060314922`,
/// `χ_∞ = 0.12802585262625815` and `2.3630` in `G_c(ζ)` (the paper prints
/// `0.031091`, `0.066725`, `0.128026` and `2.3631`, which differ from libxc by
/// up to `7.1e-6` of the correlation energy density). Checked at the ten
/// general points and at twelve more chosen for correlation: `α` from zero
/// through the switch at one to six, `ζ` to `0.95`, `s` to three, and one
/// pair of spin gradients at 120 degrees.
///
/// Measured: the energy density to `1.5e-15` of itself, every derivative to
/// `1.2e-13`. The two worst derivatives are `∂e/∂ρ_σ ≈ 3e-4` at the
/// strongest-gradient points, where terms of order `ε_c ≈ 0.05` cancel to two
/// digits; the absolute difference there is `4e-17`. The whole functional
/// carries exchange's difference as well (`3.6e-12` in a derivative, energy
/// `6e-16`) and is checked at `1e-11`.
#[test]
fn scan_correlation_away_from_the_uniform_gas_is_libxcs() {
    for (points, reference) in [
        (&reference::POINTS[..], &reference::SCANC[..]),
        (&reference::OFF_POINTS[..], &reference::SCANC_OFF[..]),
    ] {
        check_at(&ScanCorrelation, points, reference, 1e-14, 2e-13);
    }
    // The whole functional, which adds exchange's agreement.
    for (points, reference) in [
        (&reference::POINTS[..], &reference::SCAN[..]),
        (&reference::OFF_POINTS[..], &reference::SCAN_OFF[..]),
    ] {
        check_at(&Scan, points, reference, 1e-14, 1e-11);
    }
}

/// The semilocal part only: exact exchange and VV10 are declared to the
/// driver and are not in libxc's `eval_xc` either.
#[test]
fn wb97m_v_semilocal_part_is_libxc_wb97m_v() {
    check(&Wb97mV, &reference::WB97M_V, 1e-10);
}

/// The 1992 paper's constants are a different functional at this resolution.
#[test]
fn pw92_is_not_the_papers_constant_set() {
    for (row, paper) in reference::POINTS.iter().zip(&reference::PW92_PAPER) {
        let got = evaluate(&Pw92Correlation, row)[0];
        let relative = (got - paper[0]).abs() / paper[0].abs();
        assert!(
            relative > 1e-7,
            "PW92 at {row:?} is within {relative:.1e} of LDA_C_PW"
        );
    }
}

#[test]
fn vwn_parametrizations_are_libxcs() {
    check(&VwnCorrelation, &vwn::VWN5, 1e-10);
    check(&VwnRpaCorrelation, &vwn::VWN_RPA, 1e-10);
}

/// libxc's `B3LYP5` and `B3LYPG` through `eval_xc` are the semilocal part, the
/// exact exchange being the driver's — which is what `evaluate` returns too.
#[test]
fn both_b3lyps_are_libxcs() {
    check(&B3lyp, &vwn::B3LYP_VWN5, 1e-10);
    check(&B3lypG, &vwn::B3LYP_G, 1e-10);
}

/// The RPA fit is a different local correlation: VWN5 is not within 1e-3 of it
/// anywhere in the fixture, which is why the two B3LYPs disagree by tens of
/// millihartree on a molecule.
#[test]
fn vwn_rpa_is_not_vwn5() {
    for (row, rpa) in reference::POINTS.iter().zip(&vwn::VWN_RPA) {
        let got = evaluate(&VwnCorrelation, row)[0];
        let relative = (got - rpa[0]).abs() / rpa[0].abs();
        assert!(
            relative > 1e-3,
            "VWN5 at {row:?} is within {relative:.1e} of VWN-RPA"
        );
    }
}

/// PZ81 and P86 are libxc's `LDA_C_PZ` and `GGA_C_P86` at the ten general
/// points: `rs` on both sides of the PZ81 switch at one, `ζ` to `0.975`,
/// zero to strong gradients, and spin gradients that are not parallel. The
/// gradient correction alone is the difference of the two, and a mixture
/// naming the components reproduces the functional.
#[test]
fn pz81_and_p86_are_libxcs() {
    check(&Pz81Correlation, &p86::PZ81, 1e-12);
    check(&P86, &p86::P86, 1e-11);

    let mut correction = p86::P86;
    for (row, local) in correction.iter_mut().zip(&p86::PZ81) {
        for (x, l) in row.iter_mut().zip(local) {
            *x -= l;
        }
    }
    // A difference of two fixtures: the subtraction costs a digit or two
    // where the correction is small beside the local part (measured 2.7e-14).
    check_at(&P86Gradient, &reference::POINTS, &correction, 1e-12, 1e-12);

    let mixture = Mixture::new("p86", 0.0, &[(1.0, "pz81"), (1.0, "p86-gradient")]).unwrap();
    check(&mixture, &p86::P86, 1e-11);
}

/// The worst difference from libxc over a set of points, each field measured
/// against its own size or against `1e-6` of the point's natural scale for
/// that field (`|e|` for the energy density, `|e|/n`, `|e|/|∇n|²` and
/// `|e|/τ` for the derivatives), whichever is larger — so a point at
/// `n = 1e-8` is held as tightly as one at `n = 1`, which the absolute floor
/// of [`agrees`] would not do. Returns the worst energy and the worst
/// derivative difference.
fn scaled_difference(
    functional: &dyn Functional,
    points: &[[f64; 7]],
    reference: &[[f64; 8]],
) -> (f64, f64) {
    assert_eq!(points.len(), reference.len());
    let (mut worst_energy, mut worst_derivative) = (0.0_f64, 0.0_f64);
    for (row, want) in points.iter().zip(reference) {
        let got = evaluate(functional, row);
        let energy = want[0].abs();
        let gradient = row[2] + 2.0 * row[3] + row[4];
        let scales = [
            energy,
            energy / (row[0] + row[1]),
            energy / (row[0] + row[1]),
            energy / gradient,
            energy / gradient,
            energy / gradient,
            energy / (row[5] + row[6]),
            energy / (row[5] + row[6]),
        ];
        for (index, ((&g, &w), scale)) in got.iter().zip(want).zip(scales).enumerate() {
            if (3..6).contains(&index) && gradient == 0.0 {
                continue;
            }
            let difference = (g - w).abs() / w.abs().max(1e-6 * scale);
            if index == 0 {
                worst_energy = worst_energy.max(difference);
            } else {
                worst_derivative = worst_derivative.max(difference);
            }
        }
    }
    println!(
        "{}: worst scaled difference, energy {worst_energy:.2e}, derivative {worst_derivative:.2e}",
        functional.name()
    );
    (worst_energy, worst_derivative)
}

/// r²SCAN exchange and correlation are libxc's `MGGA_X_R2SCAN` and
/// `MGGA_C_R2SCAN` at thirty-eight points: the ten general ones, SCAN's twelve
/// off-uniform-gas ones, both edges of the interpolation polynomial
/// (`α = 2.49`, `2.51`), the slowly varying limit, and eleven in the density
/// tail and at extreme gradients — `n` from `1e-4` to `1e-8` with `s` from 3
/// to 60, `ζ` to `−0.99`, `α` from 0 to 200.
///
/// Measured, each field against its own size (or `1e-6` of the point's
/// natural scale for it): exchange to `1.2e-14` in the energy density and
/// `1.6e-12` in the derivatives, correlation to `1.9e-13` and `4.5e-12`. The
/// worst correlation energy is at `n = 1e-8`, `ζ = −0.99`, where the energy
/// density is `1e-13` Hartree per cubic Bohr.
#[test]
fn r2scan_exchange_and_correlation_are_libxcs() {
    let points = &r2scan::R2SCAN_POINTS[..];
    let (energy, derivative) = scaled_difference(&R2scanExchange, points, &r2scan::R2SCANX);
    assert!(
        energy < 1e-13 && derivative < 1e-11,
        "{energy:e} {derivative:e}"
    );
    let (energy, derivative) = scaled_difference(&R2scanCorrelation, points, &r2scan::R2SCANC);
    assert!(
        energy < 1e-12 && derivative < 1e-11,
        "{energy:e} {derivative:e}"
    );
    // The absolute-floor comparison every other functional here gets.
    check_at(&R2scanExchange, points, &r2scan::R2SCANX, 1e-12, 1e-11);
    check_at(&R2scanCorrelation, points, &r2scan::R2SCANC, 1e-12, 1e-11);
}

/// The sum and the three hybrids are libxc's `R2SCAN`, `R2SCANH`, `R2SCAN0`
/// and `R2SCAN50`: libxc's `eval_xc` carries the semilocal part only, the
/// stated fraction of exchange removed, as qemicore's does. Measured: the
/// energy density to `3e-14`, the derivatives to `2.3e-11` (r²SCAN50, where
/// half of exchange cancels more of correlation).
#[test]
fn r2scan_and_its_hybrids_are_libxcs() {
    let points = &r2scan::R2SCAN_POINTS[..];
    let family: [(&dyn Functional, &[[f64; 8]]); 4] = [
        (&R2scan, &r2scan::R2SCAN),
        (&R2scanh, &r2scan::R2SCANH),
        (&R2scan0, &r2scan::R2SCAN0),
        (&R2scan50, &r2scan::R2SCAN50),
    ];
    for (functional, reference) in family {
        let (energy, derivative) = scaled_difference(functional, points, reference);
        assert!(
            energy < 1e-13 && derivative < 1e-10,
            "{energy:e} {derivative:e}"
        );
    }
}

/// A fully polarised point (`ρ_β = 0` exactly): the occupied channel's
/// energy density and derivatives are libxc's, including at `τ = τ_W`, the
/// one-orbital limit, where correlation vanishes. The derivative with respect
/// to the empty channel's density is a convention (zero here) and is not
/// compared.
///
/// libxc does not evaluate an empty channel at zero: it returns the same
/// derivatives at `ρ_β = 0` and at `ρ_β = 1e-16`, and different ones from
/// `1e-14` up (measured through PySCF, `libxc_points/README.md`). Two
/// tolerances follow from that, neither a property of the functional:
///
/// - the fixture's energy density `ε ρ` differs from qemicore's by `1e-11/ρ`
///   of the exchange energy density at all four points (`3e-11` at
///   `ρ = 0.3`, `1e-6` at `ρ = 1e-5`), and is held to twice that;
/// - correlation is not analytic in `ρ_β` at full polarisation (it goes like
///   `ρ_β^{2/3}`), so its derivatives differ by up to `1.5e-7` at
///   `ρ = 1e-5` and `3.4e-11` at `ρ = 2`, and are held to
///   `4 (1e-15/ρ)^{2/3}`. Exchange has no such term and its derivatives agree
///   to `2e-13`.
#[test]
fn r2scan_at_full_polarisation_is_libxcs() {
    let pieces: [(&dyn Functional, &[[f64; 4]], f64); 2] = [
        (&R2scanExchange, &r2scan::R2SCANX_POLARISED, 0.0),
        (&R2scanCorrelation, &r2scan::R2SCANC_POLARISED, 4.0),
    ];
    for (functional, reference, threshold) in pieces {
        let mut worst = 0.0_f64;
        for (row, want) in r2scan::R2SCAN_POLARISED_POINTS.iter().zip(reference) {
            let got = evaluate(functional, row);
            assert!(got[2] == 0.0, "the empty channel has no potential here");
            let exchange = evaluate(&R2scanExchange, row)[0].abs();
            assert!(
                (got[0] - want[0]).abs() <= 2e-11 / row[0] * exchange,
                "{}: e at {row:?}: qemicore {:e}, libxc {:e}",
                functional.name(),
                got[0],
                want[0]
            );
            let scales = [exchange / row[0], exchange / row[2], exchange / row[5]];
            let allowed = threshold * (1e-15 / row[0]).powf(2.0 / 3.0) + 1e-12;
            for ((g, &w), scale) in [got[1], got[3], got[6]]
                .into_iter()
                .zip(&want[1..])
                .zip(scales)
            {
                let difference = (g - w).abs() / w.abs().max(1e-6 * scale);
                worst = worst.max(difference);
                assert!(
                    difference < allowed,
                    "{} at {row:?}: qemicore {g:e}, libxc {w:e}",
                    functional.name()
                );
            }
        }
        println!(
            "{} at ζ = 1: worst scaled derivative difference {worst:.2e}",
            functional.name()
        );
    }
}

/// The semilocal parts of ωB97X-V and B97M-V are libxc's
/// `HYB_GGA_XC_WB97X_V` and `MGGA_XC_B97M_V` at r²SCAN's thirty-eight points
/// (`libxc_points/b97.rs` repeats them): the ten general ones, twelve away
/// from the uniform gas, and eleven in the density tail and at extreme
/// gradients — `n` from `1e-4` to `1e-8` with `s` from 3 to 60, `ζ` to
/// `−0.99`. libxc's `eval_xc` carries the semilocal part only, as qemicore's
/// does; exact exchange and VV10 are in neither. The D4 variants are the same
/// point values (the unit tests hold them to the bit) and are run here too.
///
/// ωB97M-V, whose building blocks the two share, is compared at the same
/// wider set (`WB97M_V_WIDE`); its ten-point comparison above is unchanged.
#[test]
fn wb97x_v_and_b97m_v_semilocal_parts_are_libxcs() {
    let points = &b97::B97_POINTS[..];
    let family: [(&dyn Functional, &[[f64; 8]]); 5] = [
        (&Wb97xV, &b97::WB97X_V),
        (&Wb97xD4, &b97::WB97X_V),
        (&B97mV, &b97::B97M_V),
        (&B97mD4, &b97::B97M_V),
        (&Wb97mV, &b97::WB97M_V_WIDE),
    ];
    for (functional, reference) in family {
        let (energy, derivative) = scaled_difference(functional, points, reference);
        assert!(
            energy < 1e-12 && derivative < 1e-10,
            "{}: {energy:e} {derivative:e}",
            functional.name()
        );
    }
}

/// A fully polarised point (`ρ_β = 0` exactly): the occupied channel's
/// energy density and derivatives are libxc's. The derivative with respect
/// to the empty channel's density is a convention (zero here) and is not
/// compared; see `r2scan_at_full_polarisation_is_libxcs` for what libxc does
/// with an empty channel and the tolerance that follows from it.
#[test]
fn wb97x_v_and_b97m_v_at_full_polarisation_are_libxcs() {
    let pieces: [(&dyn Functional, &[[f64; 4]]); 2] = [
        (&Wb97xV, &b97::WB97X_V_POLARISED),
        (&B97mV, &b97::B97M_V_POLARISED),
    ];
    for (functional, reference) in pieces {
        let (mut worst_energy, mut worst) = (0.0_f64, 0.0_f64);
        for (row, want) in b97::B97_POLARISED_POINTS.iter().zip(reference) {
            let got = evaluate(functional, row);
            assert!(got[2] == 0.0, "the empty channel has no potential here");
            let size = want[0].abs();
            worst_energy = worst_energy.max((got[0] - want[0]).abs() / size * row[0]);
            let scales = [size / row[0], size / row[2], size / row[5]];
            for ((g, &w), scale) in [got[1], got[3], got[6]]
                .into_iter()
                .zip(&want[1..])
                .zip(scales)
            {
                worst = worst.max((g - w).abs() / w.abs().max(1e-6 * scale));
            }
        }
        println!(
            "{} at ζ = 1: worst energy difference × ρ {worst_energy:.2e}, worst scaled \
             derivative difference {worst:.2e}",
            functional.name()
        );
        assert!(
            worst_energy < 1e-10 && worst < 1e-6,
            "{worst_energy:e} {worst:e}"
        );
    }
}
