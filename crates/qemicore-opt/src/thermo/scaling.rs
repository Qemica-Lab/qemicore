//! Frequency scale factors with their published uncertainties, and the
//! propagation of that uncertainty into the thermochemistry.
//!
//! # Why a table, and why its uncertainties matter more than its values
//!
//! [`super::Conditions`] has always accepted a caller's frequency, ZPE,
//! thermal and entropy scales, and has deliberately shipped no factors: a
//! number recalled rather than transcribed has no place on a default path.
//! This module is the transcription. Every row records where it was read,
//! and every factor carries the spread its source published, because a
//! scaled frequency is only as good as the scatter left after scaling, and
//! that scatter — not the factor — is what an error budget on `G(T)` needs.
//! Nothing here is applied automatically: the default remains unscaled.
//!
//! # Two sources, two different kinds of uncertainty
//!
//! - **NIST CCCBDB** (Computational Chemistry Comparison and Benchmark
//!   DataBase, Release 22, May 2022, `vibscalex.asp` and the per-entry
//!   `vibscale2x.asp` pages, read 2026-11-09). One factor per level of
//!   theory, fitted as `c = Σνω/Σω²` of calculated harmonic `ω` to observed
//!   frequencies `ν` (mostly fundamentals), with the 1σ relative uncertainty
//!   `u² = Σω²(c − ν/ω)²/Σω²` (CCCBDB `vibnotesx.asp`). `u` is the scatter
//!   of individual frequencies about the fit, not the standard error of `c`:
//!   one scaled frequency `c ω` is uncertain by `u ω` (a relative `u/c`),
//!   [`Uncertainty::Relative`]. These are fundamental-type factors.
//! - **Kesharwani, Brauer and Martin**, J. Phys. Chem. A 119, 1701 (2015),
//!   doi:10.1021/jp508422u, Tables 1–6 (the Weigend–Ahlrichs and 6-31G(d)
//!   block), read 2026-11-09 from the open-access reprint. Separate factors
//!   for harmonic frequencies (`λ_harm`), fundamentals (`λ_fund`) and
//!   zero-point energies (`λ_ZPVE`), each with the RMS deviation remaining
//!   after scaling: cm⁻¹ per frequency for the first two
//!   ([`Uncertainty::WavenumberRmsd`]), kcal/mol per molecule for the ZPVE
//!   ([`Uncertainty::ZeroPointRmsdKcalMol`]). The table rows were parsed
//!   from the text of the reprint by script and spot-checked by eye.
//!
//! # How the uncertainty is propagated
//!
//! A per-frequency scatter becomes a per-mode `σ(ν_i)` (`u ω_i` or the
//! RMSD), which the closed-form derivatives of
//! [`crate::vibrations::uncertainty::sensitivity`] carry to ZPE, thermal
//! energy, entropy and `G`. Both the quadrature sum (modes independent,
//! `sigma`) and the linear sum (all modes moving together, `bound`) are
//! reported; the truth for a scale
//! factor's residuals lies between, since residuals within one molecule are
//! partly systematic. A ZPVE RMSD is already a per-molecule ZPE uncertainty
//! and is added to ZPE, `H` and `G` directly. [`combine`] adds such a budget
//! to one from the Hessian error model (quadrature for `sigma`, linear for
//! `bound`, sum for `shift`).

use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_common::{QError, Result};

use super::Conditions;
use crate::vibrations::uncertainty::{self, Propagated, ThermoUncertainty};

/// Where a row was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// NIST CCCBDB Release 22 (May 2022), vibrational scaling factors.
    Cccbdb,
    /// Kesharwani, Brauer and Martin, J. Phys. Chem. A 119, 1701 (2015).
    KesharwaniBrauerMartin2015,
}

impl Source {
    /// Citation text for reports.
    #[must_use]
    pub fn citation(self) -> &'static str {
        match self {
            Self::Cccbdb => {
                "NIST Computational Chemistry Comparison and Benchmark Database, \
                 NIST Standard Reference Database 101, Release 22 (May 2022), \
                 vibrational frequency scaling factors"
            }
            Self::KesharwaniBrauerMartin2015 => {
                "M. K. Kesharwani, B. Brauer and J. M. L. Martin, J. Phys. Chem. A \
                 119, 1701 (2015), doi:10.1021/jp508422u"
            }
        }
    }
}

/// The published spread of a scale factor, in the source's own form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Uncertainty {
    /// The CCCBDB `u`, the 1σ scatter of the factor itself over individual
    /// frequencies: a scaled frequency `ν = c ω` has `σ(ν) = u ω`, a
    /// relative spread of `u/c`.
    Relative(f64),
    /// RMS deviation of scaled frequencies, cm⁻¹ per frequency.
    WavenumberRmsd(f64),
    /// RMS deviation of scaled zero-point energies, kcal/mol per molecule.
    ZeroPointRmsdKcalMol(f64),
}

/// One factor and its spread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Factor {
    /// The multiplier for calculated harmonic frequencies.
    pub value: f64,
    /// The spread left after scaling, as published.
    pub uncertainty: Uncertainty,
}

/// One level of theory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entry {
    /// Method as printed by the source (ASCII; `wB97X-D` for ωB97X-D).
    pub method: &'static str,
    /// Basis set as printed by the source.
    pub basis: &'static str,
    /// Factor toward true harmonic frequencies, where published.
    pub harmonic: Option<Factor>,
    /// Factor toward observed fundamentals.
    pub fundamental: Option<Factor>,
    /// Factor for zero-point vibrational energies, where published.
    pub zero_point: Option<Factor>,
    /// Where the row was read.
    pub source: Source,
}

const fn cccbdb(method: &'static str, basis: &'static str, value: f64, u: f64) -> Entry {
    Entry {
        method,
        basis,
        harmonic: None,
        fundamental: Some(Factor {
            value,
            uncertainty: Uncertainty::Relative(u),
        }),
        zero_point: None,
        source: Source::Cccbdb,
    }
}

const fn kbm(
    method: &'static str,
    basis: &'static str,
    harmonic: [f64; 2],
    fundamental: [f64; 2],
    zero_point: [f64; 2],
) -> Entry {
    Entry {
        method,
        basis,
        harmonic: Some(Factor {
            value: harmonic[0],
            uncertainty: Uncertainty::WavenumberRmsd(harmonic[1]),
        }),
        fundamental: Some(Factor {
            value: fundamental[0],
            uncertainty: Uncertainty::WavenumberRmsd(fundamental[1]),
        }),
        zero_point: Some(Factor {
            value: zero_point[0],
            uncertainty: Uncertainty::ZeroPointRmsdKcalMol(zero_point[1]),
        }),
        source: Source::KesharwaniBrauerMartin2015,
    }
}

/// Every transcribed row. CCCBDB rows first (`factor ± u`, as printed on
/// the per-entry pages), then Kesharwani–Brauer–Martin Tables 1–6, def2 and
/// 6-31G(d)/N07D block: `[λ, RMSD]` for harmonic (cm⁻¹), fundamental (cm⁻¹)
/// and ZPVE (kcal/mol).
pub const TABLE: &[Entry] = &[
    cccbdb("HF", "STO-3G", 0.817, 0.048),
    cccbdb("HF", "3-21G", 0.906, 0.044),
    cccbdb("HF", "6-31G", 0.903, 0.040),
    cccbdb("HF", "6-31G*", 0.899, 0.025),
    cccbdb("HF", "6-31G**", 0.903, 0.026),
    cccbdb("HF", "cc-pVDZ", 0.908, 0.025),
    cccbdb("HF", "cc-pVTZ", 0.910, 0.027),
    cccbdb("B3LYP", "6-31G*", 0.960, 0.022),
    cccbdb("B3LYP", "cc-pVTZ", 0.967, 0.018),
    cccbdb("MP2", "6-31G*", 0.943, 0.027),
    cccbdb("MP2", "cc-pVTZ", 0.950, 0.072),
    kbm(
        "SCS-MP2",
        "def2-SVP",
        [0.9854, 28.58],
        [0.9487, 41.77],
        [0.971, 0.119],
    ),
    kbm(
        "SCS-MP2",
        "def2-SVPD",
        [0.9938, 30.91],
        [0.9567, 45.91],
        [0.9798, 0.138],
    ),
    kbm(
        "SCS-MP2",
        "def2-TZVP",
        [0.996, 24.64],
        [0.9589, 36.61],
        [0.9791, 0.11],
    ),
    kbm(
        "SCS-MP2",
        "def2-TZVPD",
        [0.9987, 23.61],
        [0.9615, 35.98],
        [0.9818, 0.104],
    ),
    kbm(
        "SCS-MP2",
        "def2-TZVPP",
        [0.992, 22.84],
        [0.955, 38.04],
        [0.976, 0.103],
    ),
    kbm(
        "SCS-MP2",
        "def2-TZVPPD",
        [0.9936, 23.89],
        [0.9565, 39.18],
        [0.9775, 0.108],
    ),
    kbm(
        "SCS-MP2",
        "def2-QZVP",
        [0.9919, 21.13],
        [0.9549, 37.03],
        [0.9762, 0.097],
    ),
    kbm(
        "SCS-MP2",
        "def2-QZVPD",
        [0.9923, 21.37],
        [0.9553, 37.08],
        [0.9766, 0.097],
    ),
    kbm(
        "SCS-MP2",
        "6-31G(d)",
        [0.9896, 53.72],
        [0.9527, 59.88],
        [0.97, 0.223],
    ),
    kbm(
        "SCS-MP2",
        "N07D",
        [0.9864, 48.34],
        [0.9495, 61.61],
        [0.9705, 0.222],
    ),
    kbm(
        "MP2",
        "def2-SVP",
        [0.9835, 35.87],
        [0.9468, 50.17],
        [0.9697, 0.14],
    ),
    kbm(
        "MP2",
        "def2-SVPD",
        [0.9928, 39.28],
        [0.9557, 54.51],
        [0.9791, 0.159],
    ),
    kbm(
        "MP2",
        "def2-TZVP",
        [0.9946, 31.78],
        [0.9575, 45.35],
        [0.9784, 0.132],
    ),
    kbm(
        "MP2",
        "def2-TZVPD",
        [0.9976, 31.02],
        [0.9604, 44.79],
        [0.9812, 0.125],
    ),
    kbm(
        "MP2",
        "def2-TZVPP",
        [0.9913, 30.78],
        [0.9543, 46.46],
        [0.976, 0.123],
    ),
    kbm(
        "MP2",
        "def2-TZVPPD",
        [0.9931, 32.05],
        [0.956, 47.68],
        [0.9775, 0.128],
    ),
    kbm(
        "MP2",
        "def2-QZVP",
        [0.9915, 29.73],
        [0.9545, 45.77],
        [0.9764, 0.117],
    ),
    kbm(
        "MP2",
        "def2-QZVPD",
        [0.992, 30.03],
        [0.955, 45.88],
        [0.9769, 0.118],
    ),
    kbm(
        "MP2",
        "6-31G(d)",
        [0.9869, 60.08],
        [0.9501, 67.61],
        [0.9672, 0.256],
    ),
    kbm(
        "MP2",
        "N07D",
        [0.9856, 55.7],
        [0.9488, 69.24],
        [0.9701, 0.245],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-SVP",
        [0.9854, 21.7],
        [0.9487, 31.27],
        [0.9716, 0.079],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-SVPD",
        [0.9901, 23.83],
        [0.9532, 36.5],
        [0.9773, 0.089],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-TZVP",
        [0.9911, 12.29],
        [0.9542, 24.35],
        [0.9752, 0.053],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-TZVPD",
        [0.9926, 12.57],
        [0.9557, 24.52],
        [0.9766, 0.061],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-TZVPP",
        [0.9892, 10.45],
        [0.9523, 25.46],
        [0.9737, 0.052],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-TZVPPD",
        [0.99, 11.17],
        [0.9532, 26.36],
        [0.9746, 0.057],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-QZVP",
        [0.9897, 10.46],
        [0.9529, 25.43],
        [0.9743, 0.052],
    ),
    kbm(
        "B2GP-PLYP",
        "def2-QZVPD",
        [0.99, 10.71],
        [0.9532, 25.43],
        [0.9746, 0.053],
    ),
    kbm(
        "B2GP-PLYP",
        "6-31G(d)",
        [0.9841, 37.54],
        [0.9474, 42.95],
        [0.9649, 0.144],
    ),
    kbm(
        "B2GP-PLYP",
        "N07D",
        [0.9865, 29.41],
        [0.9497, 42.82],
        [0.9707, 0.133],
    ),
    kbm(
        "B2PLYP",
        "def2-SVP",
        [0.9952, 23.07],
        [0.9581, 32.21],
        [0.9808, 0.087],
    ),
    kbm(
        "B2PLYP",
        "def2-SVPD",
        [0.9989, 25.52],
        [0.9617, 37.99],
        [0.9859, 0.098],
    ),
    kbm(
        "B2PLYP",
        "def2-TZVP",
        [0.9995, 14.04],
        [0.9623, 25.98],
        [0.9832, 0.065],
    ),
    kbm(
        "B2PLYP",
        "def2-TZVPD",
        [1.0008, 14.03],
        [0.9636, 26.07],
        [0.9844, 0.073],
    ),
    kbm(
        "B2PLYP",
        "def2-TZVPP",
        [0.9977, 11.71],
        [0.9605, 26.51],
        [0.9818, 0.063],
    ),
    kbm(
        "B2PLYP",
        "def2-TZVPPD",
        [0.9985, 12.53],
        [0.9613, 27.49],
        [0.9825, 0.069],
    ),
    kbm(
        "B2PLYP",
        "def2-QZVP",
        [0.9983, 11.3],
        [0.9612, 26.35],
        [0.9824, 0.064],
    ),
    kbm(
        "B2PLYP",
        "def2-QZVPD",
        [0.9987, 11.58],
        [0.9615, 26.37],
        [0.9827, 0.065],
    ),
    kbm(
        "B2PLYP",
        "6-31G(d)",
        [0.9932, 40.78],
        [0.9563, 45.87],
        [0.9735, 0.155],
    ),
    kbm(
        "B2PLYP",
        "N07D",
        [0.9957, 31.99],
        [0.9586, 44.74],
        [0.9794, 0.144],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-SVP",
        [0.9917, 22.53],
        [0.9548, 33.48],
        [0.9784, 0.079],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-SVPD",
        [0.9972, 23.81],
        [0.9601, 37.63],
        [0.9848, 0.088],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-TZVP",
        [0.9989, 12.24],
        [0.9617, 25.79],
        [0.9834, 0.051],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-TZVPD",
        [1.0007, 11.57],
        [0.9634, 25.52],
        [0.9852, 0.053],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-TZVPP",
        [0.9967, 10.2],
        [0.9596, 26.96],
        [0.9818, 0.05],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-TZVPPD",
        [0.9977, 10.56],
        [0.9606, 27.69],
        [0.9827, 0.053],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-QZVP",
        [0.9971, 9.78],
        [0.96, 26.79],
        [0.9823, 0.049],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "def2-QZVPD",
        [0.9975, 9.93],
        [0.9604, 26.74],
        [0.9827, 0.049],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "6-31G(d)",
        [0.9918, 38.33],
        [0.9549, 44.37],
        [0.9731, 0.147],
    ),
    kbm(
        "DSD-PBEP86-D2",
        "N07D",
        [0.9931, 31.02],
        [0.9561, 45.08],
        [0.9779, 0.142],
    ),
    kbm(
        "M06-2X",
        "def2-SVP",
        [0.9855, 49.57],
        [0.949, 40.63],
        [0.9762, 0.179],
    ),
    kbm(
        "M06-2X",
        "def2-SVPD",
        [0.9873, 47.76],
        [0.9507, 42.07],
        [0.9795, 0.162],
    ),
    kbm(
        "M06-2X",
        "def2-TZVP",
        [0.9871, 37.26],
        [0.9505, 27.72],
        [0.9754, 0.134],
    ),
    kbm(
        "M06-2X",
        "def2-TZVPD",
        [0.9876, 37.59],
        [0.951, 28.37],
        [0.976, 0.139],
    ),
    kbm(
        "M06-2X",
        "def2-TZVPP",
        [0.9865, 37.46],
        [0.9499, 28.22],
        [0.9748, 0.139],
    ),
    kbm(
        "M06-2X",
        "def2-TZVPPD",
        [0.9867, 37.17],
        [0.9501, 28.37],
        [0.9751, 0.137],
    ),
    kbm(
        "M06-2X",
        "def2-QZVP",
        [0.9869, 36.84],
        [0.9503, 27.99],
        [0.9753, 0.132],
    ),
    kbm(
        "M06-2X",
        "def2-QZVPD",
        [0.987, 36.85],
        [0.9504, 28.01],
        [0.9754, 0.132],
    ),
    kbm(
        "M06-2X",
        "6-31G(d)",
        [0.9827, 40.34],
        [0.9463, 30.24],
        [0.9678, 0.116],
    ),
    kbm(
        "M06-2X",
        "N07D",
        [0.9862, 35.75],
        [0.9496, 30.29],
        [0.9745, 0.13],
    ),
    kbm(
        "M06",
        "def2-SVP",
        [0.9992, 51.3],
        [0.9621, 46.39],
        [0.9916, 0.193],
    ),
    kbm(
        "M06",
        "def2-SVPD",
        [1.0007, 51.25],
        [0.9636, 49.16],
        [0.9951, 0.178],
    ),
    kbm(
        "M06",
        "def2-TZVP",
        [0.998, 41.71],
        [0.961, 34.42],
        [0.9876, 0.155],
    ),
    kbm(
        "M06",
        "def2-TZVPD",
        [0.9985, 41.52],
        [0.9614, 34.41],
        [0.9881, 0.159],
    ),
    kbm(
        "M06",
        "def2-TZVPP",
        [0.9959, 42.32],
        [0.9589, 36.56],
        [0.986, 0.165],
    ),
    kbm(
        "M06",
        "def2-TZVPPD",
        [0.9961, 41.85],
        [0.9591, 36.43],
        [0.9863, 0.163],
    ),
    kbm(
        "M06",
        "def2-QZVP",
        [0.9959, 39.71],
        [0.9589, 34.1],
        [0.9856, 0.152],
    ),
    kbm(
        "M06",
        "def2-QZVPD",
        [0.996, 39.28],
        [0.959, 33.76],
        [0.9858, 0.148],
    ),
    kbm(
        "M06",
        "6-31G(d)",
        [0.9955, 36.34],
        [0.9585, 30.62],
        [0.9829, 0.112],
    ),
    kbm(
        "M06",
        "N07D",
        [0.9978, 40.33],
        [0.9607, 40.25],
        [0.9886, 0.147],
    ),
    kbm(
        "TPSS0",
        "def2-SVP",
        [0.9842, 37.02],
        [0.9477, 29.11],
        [0.971, 0.127],
    ),
    kbm(
        "TPSS0",
        "def2-SVPD",
        [0.986, 33.64],
        [0.9494, 29.61],
        [0.9741, 0.112],
    ),
    kbm(
        "TPSS0",
        "def2-TZVP",
        [0.9871, 28.08],
        [0.9505, 18.39],
        [0.9729, 0.094],
    ),
    kbm(
        "TPSS0",
        "def2-TZVPD",
        [0.9876, 28.12],
        [0.9509, 18.79],
        [0.9733, 0.1],
    ),
    kbm(
        "TPSS0",
        "def2-TZVPP",
        [0.9865, 28.27],
        [0.9499, 19.22],
        [0.9723, 0.101],
    ),
    kbm(
        "TPSS0",
        "def2-TZVPPD",
        [0.9867, 27.9],
        [0.9501, 19.52],
        [0.9725, 0.101],
    ),
    kbm(
        "TPSS0",
        "def2-QZVP",
        [0.9869, 27.65],
        [0.9503, 18.67],
        [0.9725, 0.097],
    ),
    kbm(
        "TPSS0",
        "def2-QZVPD",
        [0.9871, 27.62],
        [0.9504, 18.65],
        [0.9727, 0.097],
    ),
    kbm(
        "TPSS0",
        "6-31G(d)",
        [0.981, 38.75],
        [0.9446, 31.61],
        [0.9632, 0.108],
    ),
    kbm(
        "TPSS0",
        "N07D",
        [0.9855, 28.47],
        [0.9489, 25.87],
        [0.9706, 0.11],
    ),
    kbm(
        "B3LYP",
        "def2-SVP",
        [1.0044, 38.89],
        [0.9671, 32.39],
        [0.9912, 0.143],
    ),
    kbm(
        "B3LYP",
        "def2-SVPD",
        [1.0045, 36.1],
        [0.9671, 35.13],
        [0.9935, 0.123],
    ),
    kbm(
        "B3LYP",
        "def2-TZVP",
        [1.0044, 26.76],
        [0.9671, 19.65],
        [0.9896, 0.092],
    ),
    kbm(
        "B3LYP",
        "def2-TZVPD",
        [1.0047, 26.66],
        [0.9674, 20.11],
        [0.9898, 0.102],
    ),
    kbm(
        "B3LYP",
        "def2-TZVPP",
        [1.0029, 25.96],
        [0.9657, 20.11],
        [0.9883, 0.099],
    ),
    kbm(
        "B3LYP",
        "def2-TZVPPD",
        [1.003, 25.58],
        [0.9658, 20.69],
        [0.9885, 0.099],
    ),
    kbm(
        "B3LYP",
        "def2-QZVP",
        [1.0037, 25.34],
        [0.9665, 19.63],
        [0.9891, 0.094],
    ),
    kbm(
        "B3LYP",
        "def2-QZVPD",
        [1.0039, 25.37],
        [0.9666, 19.64],
        [0.9892, 0.094],
    ),
    kbm(
        "B3LYP",
        "6-31G(d)",
        [1.0008, 41.58],
        [0.9636, 36.18],
        [0.9825, 0.113],
    ),
    kbm(
        "B3LYP",
        "N07D",
        [1.0032, 30.31],
        [0.9659, 31.74],
        [0.9883, 0.122],
    ),
    kbm(
        "PBE0",
        "def2-SVP",
        [0.9915, 43.87],
        [0.9547, 38.49],
        [0.9817, 0.161],
    ),
    kbm(
        "PBE0",
        "def2-SVPD",
        [0.993, 42.28],
        [0.9561, 40.42],
        [0.9848, 0.142],
    ),
    kbm(
        "PBE0",
        "def2-TZVP",
        [0.9944, 32.22],
        [0.9575, 25.84],
        [0.983, 0.119],
    ),
    kbm(
        "PBE0",
        "def2-TZVPD",
        [0.9949, 32.29],
        [0.958, 26.24],
        [0.9834, 0.124],
    ),
    kbm(
        "PBE0",
        "def2-TZVPP",
        [0.9935, 32.53],
        [0.9566, 26.91],
        [0.9821, 0.127],
    ),
    kbm(
        "PBE0",
        "def2-TZVPPD",
        [0.9937, 32.3],
        [0.9568, 27.29],
        [0.9824, 0.127],
    ),
    kbm(
        "PBE0",
        "def2-QZVP",
        [0.9942, 32.05],
        [0.9573, 26.61],
        [0.9828, 0.123],
    ),
    kbm(
        "PBE0",
        "def2-QZVPD",
        [0.9944, 32.08],
        [0.9575, 26.62],
        [0.983, 0.123],
    ),
    kbm(
        "PBE0",
        "6-31G(d)",
        [0.9885, 36.25],
        [0.9518, 29.86],
        [0.9733, 0.102],
    ),
    kbm(
        "PBE0",
        "N07D",
        [0.9919, 32.54],
        [0.955, 32.21],
        [0.9802, 0.129],
    ),
    kbm(
        "B97-1",
        "def2-SVP",
        [1.0023, 35.75],
        [0.9651, 32.0],
        [0.9903, 0.119],
    ),
    kbm(
        "B97-1",
        "def2-SVPD",
        [1.0031, 34.25],
        [0.9658, 35.38],
        [0.9929, 0.105],
    ),
    kbm(
        "B97-1",
        "def2-TZVP",
        [1.0034, 23.96],
        [0.9661, 20.3],
        [0.99, 0.07],
    ),
    kbm(
        "B97-1",
        "def2-TZVPD",
        [1.0038, 23.33],
        [0.9665, 20.1],
        [0.9903, 0.078],
    ),
    kbm(
        "B97-1",
        "def2-TZVPP",
        [1.0023, 24.1],
        [0.9651, 21.46],
        [0.989, 0.082],
    ),
    kbm(
        "B97-1",
        "def2-TZVPPD",
        [1.0025, 23.57],
        [0.9652, 21.79],
        [0.9892, 0.083],
    ),
    kbm(
        "B97-1",
        "def2-QZVP",
        [1.0029, 23.75],
        [0.9657, 21.21],
        [0.9896, 0.08],
    ),
    kbm(
        "B97-1",
        "def2-QZVPD",
        [1.0031, 23.65],
        [0.9658, 21.07],
        [0.9897, 0.079],
    ),
    kbm(
        "B97-1",
        "6-31G(d)",
        [0.9993, 35.22],
        [0.9622, 31.52],
        [0.9822, 0.085],
    ),
    kbm(
        "B97-1",
        "N07D",
        [1.0021, 27.25],
        [0.9648, 30.84],
        [0.9884, 0.101],
    ),
    kbm(
        "TPSS",
        "def2-SVP",
        [1.019, 37.54],
        [0.9811, 33.85],
        [1.0019, 0.131],
    ),
    kbm(
        "TPSS",
        "def2-SVPD",
        [1.0193, 31.64],
        [0.9814, 33.31],
        [1.0041, 0.121],
    ),
    kbm(
        "TPSS",
        "def2-TZVP",
        [1.0194, 26.33],
        [0.9815, 25.07],
        [1.002, 0.096],
    ),
    kbm(
        "TPSS",
        "def2-TZVPD",
        [1.0198, 25.13],
        [0.9819, 24.26],
        [1.0023, 0.101],
    ),
    kbm(
        "TPSS",
        "def2-TZVPP",
        [1.0188, 24.76],
        [0.981, 23.72],
        [1.0013, 0.098],
    ),
    kbm(
        "TPSS",
        "def2-TZVPPD",
        [1.019, 24.1],
        [0.9811, 23.98],
        [1.0016, 0.1],
    ),
    kbm(
        "TPSS",
        "def2-QZVP",
        [1.0192, 24.19],
        [0.9814, 23.57],
        [1.0015, 0.098],
    ),
    kbm(
        "TPSS",
        "def2-QZVPD",
        [1.0194, 24.07],
        [0.9815, 23.51],
        [1.0017, 0.099],
    ),
    kbm(
        "TPSS",
        "6-31G(d)",
        [1.0153, 52.92],
        [0.9776, 50.23],
        [0.9941, 0.17],
    ),
    kbm(
        "TPSS",
        "N07D",
        [1.0188, 33.74],
        [0.9809, 37.02],
        [1.0005, 0.142],
    ),
    kbm(
        "M06L",
        "def2-SVP",
        [0.9958, 42.58],
        [0.9588, 40.85],
        [0.9858, 0.142],
    ),
    kbm(
        "M06L",
        "def2-SVPD",
        [0.9978, 41.21],
        [0.9607, 41.99],
        [0.9893, 0.137],
    ),
    kbm(
        "M06L",
        "def2-TZVP",
        [0.9965, 32.38],
        [0.9595, 26.65],
        [0.9824, 0.11],
    ),
    kbm(
        "M06L",
        "def2-TZVPD",
        [0.997, 32.77],
        [0.9599, 26.95],
        [0.9829, 0.117],
    ),
    kbm(
        "M06L",
        "def2-TZVPP",
        [0.9949, 31.5],
        [0.958, 27.69],
        [0.9817, 0.116],
    ),
    kbm(
        "M06L",
        "def2-TZVPPD",
        [0.9954, 31.0],
        [0.9584, 27.05],
        [0.9823, 0.113],
    ),
    kbm(
        "M06L",
        "def2-QZVP",
        [0.9945, 28.76],
        [0.9575, 25.49],
        [0.9813, 0.102],
    ),
    kbm(
        "M06L",
        "def2-QZVPD",
        [0.9946, 27.98],
        [0.9576, 25.03],
        [0.9814, 0.095],
    ),
    kbm(
        "M06L",
        "6-31G(d)",
        [0.9959, 39.86],
        [0.9589, 37.13],
        [0.9812, 0.116],
    ),
    kbm(
        "M06L",
        "N07D",
        [0.9967, 33.38],
        [0.9596, 36.52],
        [0.985, 0.118],
    ),
    kbm(
        "BP86",
        "def2-SVP",
        [1.034, 38.38],
        [0.9956, 37.02],
        [1.0207, 0.128],
    ),
    kbm(
        "BP86",
        "def2-SVPD",
        [1.0341, 36.03],
        [0.9956, 39.72],
        [1.0232, 0.112],
    ),
    kbm(
        "BP86",
        "def2-TZVP",
        [1.0337, 25.64],
        [0.9953, 26.44],
        [1.0192, 0.087],
    ),
    kbm(
        "BP86",
        "def2-TZVPD",
        [1.0342, 24.63],
        [0.9958, 25.87],
        [1.0196, 0.094],
    ),
    kbm(
        "BP86",
        "def2-TZVPP",
        [1.0325, 23.74],
        [0.9941, 25.55],
        [1.0181, 0.094],
    ),
    kbm(
        "BP86",
        "def2-TZVPPD",
        [1.0327, 23.31],
        [0.9943, 26.01],
        [1.0193, 0.092],
    ),
    kbm(
        "BP86",
        "def2-QZVP",
        [1.0336, 22.69],
        [0.9951, 24.87],
        [1.0191, 0.088],
    ),
    kbm(
        "BP86",
        "def2-QZVPD",
        [1.0338, 22.69],
        [0.9953, 24.84],
        [1.0193, 0.088],
    ),
    kbm(
        "BP86",
        "6-31G(d)",
        [1.0316, 46.92],
        [0.9932, 45.2],
        [1.0131, 0.134],
    ),
    kbm(
        "BP86",
        "N07D",
        [1.0329, 32.63],
        [0.9945, 38.51],
        [1.0181, 0.131],
    ),
    kbm(
        "PBE",
        "def2-SVP",
        [1.0303, 40.7],
        [0.992, 39.33],
        [1.0179, 0.137],
    ),
    kbm(
        "PBE",
        "def2-SVPD",
        [1.0302, 38.49],
        [0.9919, 42.13],
        [1.0203, 0.115],
    ),
    kbm(
        "PBE",
        "def2-TZVP",
        [1.0306, 26.68],
        [0.9923, 28.0],
        [1.0171, 0.086],
    ),
    kbm(
        "PBE",
        "def2-TZVPD",
        [1.0311, 25.14],
        [0.9928, 27.07],
        [1.0175, 0.094],
    ),
    kbm(
        "PBE",
        "def2-TZVPP",
        [1.0295, 24.64],
        [0.9912, 26.82],
        [1.016, 0.094],
    ),
    kbm(
        "PBE",
        "def2-TZVPPD",
        [1.0297, 24.14],
        [0.9914, 27.32],
        [1.0163, 0.096],
    ),
    kbm(
        "PBE",
        "def2-QZVP",
        [1.0306, 23.44],
        [0.9922, 26.27],
        [1.0171, 0.09],
    ),
    kbm(
        "PBE",
        "def2-QZVPD",
        [1.0308, 23.48],
        [0.9925, 26.28],
        [1.0173, 0.09],
    ),
    kbm(
        "PBE",
        "6-31G(d)",
        [1.0273, 46.75],
        [0.9891, 45.18],
        [1.0095, 0.132],
    ),
    kbm(
        "PBE",
        "N07D",
        [1.0288, 33.03],
        [0.9905, 39.14],
        [1.0149, 0.131],
    ),
    kbm(
        "wB97X-D",
        "def2-SVP",
        [0.9891, 43.1],
        [0.9524, 36.32],
        [0.9788, 0.154],
    ),
    kbm(
        "wB97X-D",
        "def2-SVPD",
        [0.991, 41.64],
        [0.9542, 38.35],
        [0.9821, 0.138],
    ),
    kbm(
        "wB97X-D",
        "def2-TZVP",
        [0.9914, 33.33],
        [0.9546, 25.38],
        [0.9791, 0.12],
    ),
    kbm(
        "wB97X-D",
        "def2-TZVPD",
        [0.992, 33.21],
        [0.9552, 25.5],
        [0.9796, 0.122],
    ),
    kbm(
        "wB97X-D",
        "def2-TZVPP",
        [0.9901, 33.91],
        [0.9533, 27.2],
        [0.9779, 0.127],
    ),
    kbm(
        "wB97X-D",
        "def2-TZVPPD",
        [0.9903, 33.49],
        [0.9536, 27.31],
        [0.9782, 0.125],
    ),
    kbm(
        "wB97X-D",
        "def2-QZVP",
        [0.991, 33.59],
        [0.9542, 26.64],
        [0.9788, 0.122],
    ),
    kbm(
        "wB97X-D",
        "def2-QZVPD",
        [0.9911, 33.52],
        [0.9543, 26.6],
        [0.9789, 0.122],
    ),
    kbm(
        "wB97X-D",
        "6-31G(d)",
        [0.9867, 33.61],
        [0.9501, 25.26],
        [0.9709, 0.092],
    ),
    kbm(
        "wB97X-D",
        "N07D",
        [0.9903, 32.5],
        [0.9535, 30.75],
        [0.9777, 0.123],
    ),
];

/// Case-, space- and hyphen-insensitive method key (`ω` read as `w`).
fn method_key(name: &str) -> String {
    name.chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_'))
        .map(|c| if c == 'ω' || c == 'Ω' { 'w' } else { c })
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Case- and space-insensitive basis key, with the Pople polarization
/// spellings unified: `6-31G(d)` is `6-31G*`, `6-31G(d,p)` is `6-31G**`.
fn basis_key(name: &str) -> String {
    let compact: String = name
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    compact.replace("(d,p)", "**").replace("(d)", "*")
}

/// Every row for this level of theory, from every source, in table order.
/// Empty when nothing was transcribed for it; no factor is ever inferred.
#[must_use]
pub fn lookup(method: &str, basis: &str) -> Vec<&'static Entry> {
    let (m, b) = (method_key(method), basis_key(basis));
    TABLE
        .iter()
        .filter(|e| method_key(e.method) == m && basis_key(e.basis) == b)
        .collect()
}

impl Entry {
    /// Conditions with this row's factors applied to `base`.
    ///
    /// Thermal populations and entropy use the fundamental factor, because
    /// the levels a partition function sums are closer to observed
    /// fundamentals than to harmonic ones; the zero-point energy uses the
    /// ZPVE factor where the source has one (otherwise it inherits the
    /// fundamental one). The harmonic factor is for comparing with
    /// experimental harmonic frequencies and is not applied here.
    ///
    /// # Errors
    /// Refuses a row without a fundamental factor.
    pub fn conditions(&self, base: Conditions) -> Result<Conditions> {
        let fundamental = self.fundamental.ok_or_else(|| QError::InvalidInput {
            field: "thermo.scaling".into(),
            message: format!("{}/{} has no fundamental factor", self.method, self.basis),
        })?;
        Ok(Conditions {
            frequency_scale: fundamental.value,
            zpe_scale: self.zero_point.map(|z| z.value),
            thermal_scale: None,
            entropy_scale: None,
            ..base
        })
    }
}

/// The thermochemical uncertainty a scale factor's published spread implies
/// at `conditions` (normally [`Entry::conditions`]) for these raw
/// wavenumbers (cm⁻¹; nonpositive modes contribute nothing, as in thermo).
///
/// The fundamental factor's per-frequency spread is propagated to every
/// term; when the row also has a ZPVE factor, the ZPE (and so `H` and `G`)
/// takes the ZPVE spread instead of the frequency spread.
///
/// # Errors
/// Refuses a row without a fundamental factor and invalid conditions.
pub fn propagate(
    entry: &Entry,
    wavenumbers: &[f64],
    conditions: &Conditions,
) -> Result<ThermoUncertainty> {
    conditions.validate()?;
    let fundamental = entry.fundamental.ok_or_else(|| QError::InvalidInput {
        field: "thermo.scaling".into(),
        message: format!("{}/{} has no fundamental factor", entry.method, entry.basis),
    })?;
    let scale = conditions.frequency_scale;
    let separate_zpe = match entry.zero_point {
        Some(Factor {
            uncertainty: Uncertainty::ZeroPointRmsdKcalMol(rmsd),
            ..
        }) => Some(rmsd * HARTREE_PER_KCAL_MOL),
        _ => None,
    };
    let t = conditions.temperature;
    // [quantity][quadrature sum of squares, linear sum]; quantities are
    // ZPE, thermal, H, S, G.
    let mut acc = [[0.0_f64; 2]; 5];
    for &raw in wavenumbers {
        // The source's spread is on the SCALED frequency; the sensitivities
        // are with respect to the raw one, which the scale multiplies.
        let sigma = match fundamental.uncertainty {
            Uncertainty::Relative(u) => u * raw.abs() / scale,
            Uncertainty::WavenumberRmsd(r) => r / scale,
            Uncertainty::ZeroPointRmsdKcalMol(_) => 0.0,
        };
        let d = uncertainty::sensitivity(raw, conditions);
        // `d.enthalpy` carries the zero-point level as it enters the energy,
        // which under Li et al. eq 4 is the damped `w ZPE`, not the reported
        // ZPE of `d.zero_point_energy`. With a separate ZPVE spread only the
        // thermal part takes the frequency spread.
        let (zpe, enthalpy) = if separate_zpe.is_some() {
            (0.0, d.thermal)
        } else {
            (d.zero_point_energy, d.enthalpy)
        };
        for (q, dq) in [
            zpe,
            d.thermal,
            enthalpy,
            d.entropy,
            enthalpy - t * d.entropy,
        ]
        .into_iter()
        .enumerate()
        {
            acc[q][0] += (dq * sigma).powi(2);
            acc[q][1] += (dq * sigma).abs();
        }
    }
    if let Some(zpe) = separate_zpe {
        for q in [0, 2, 4] {
            acc[q][0] += zpe * zpe;
            acc[q][1] += zpe;
        }
    }
    let make = |a: [f64; 2]| Propagated {
        sigma: Some(a[0].sqrt()),
        bound: Some(a[1]),
        shift: None,
    };
    Ok(ThermoUncertainty {
        zero_point_energy: make(acc[0]),
        thermal: make(acc[1]),
        enthalpy: make(acc[2]),
        entropy: make(acc[3]),
        gibbs: make(acc[4]),
        unresolved_modes: Vec::new(),
    })
}

/// Add two independent error budgets: `sigma` in quadrature, `bound`
/// linearly and `shift` as a sum, each present when either side has it.
#[must_use]
pub fn combine(a: &ThermoUncertainty, b: &ThermoUncertainty) -> ThermoUncertainty {
    let add = |x: Propagated, y: Propagated| Propagated {
        sigma: match (x.sigma, y.sigma) {
            (Some(p), Some(q)) => Some(p.hypot(q)),
            (p, q) => p.or(q),
        },
        bound: match (x.bound, y.bound) {
            (Some(p), Some(q)) => Some(p + q),
            (p, q) => p.or(q),
        },
        shift: match (x.shift, y.shift) {
            (Some(p), Some(q)) => Some(p + q),
            (p, q) => p.or(q),
        },
    };
    let mut unresolved = a.unresolved_modes.clone();
    for m in &b.unresolved_modes {
        if !unresolved.contains(m) {
            unresolved.push(*m);
        }
    }
    unresolved.sort_unstable();
    ThermoUncertainty {
        zero_point_energy: add(a.zero_point_energy, b.zero_point_energy),
        thermal: add(a.thermal, b.thermal),
        enthalpy: add(a.enthalpy, b.enthalpy),
        entropy: add(a.entropy, b.entropy),
        gibbs: add(a.gibbs, b.gibbs),
        unresolved_modes: unresolved,
    }
}

#[cfg(test)]
mod tests;
