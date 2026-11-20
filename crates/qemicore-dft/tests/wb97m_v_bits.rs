//! ωB97M-V, bit for bit.
//!
//! The semilocal-plus-nonlocal term ωB97M-V runs on is shared with the
//! functionals that came after it (`qemicore_dft::nonlocal_xc`), and its
//! power-series building blocks with ωB97X-V and B97M-V, which call them
//! from `qemicore_dft::functional::wb97m_v`. The numbers below were recorded
//! on the commit before either was shared (de707d8) and are compared as bit
//! patterns: a restricted and an unrestricted single point, each with the
//! energy the driver reports and the semilocal and nonlocal parts assembled
//! independently of it.
//!
//! The patterns are those of one machine (aarch64 macOS). Elementary
//! functions of another platform's library may differ in the last place; a
//! failure there with every other ωB97M-V test passing is that, and the
//! patterns are to be re-recorded on the commit named above.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::wb97m_v::{MINIMUM_ANGULAR_DEGREE, MINIMUM_RADIAL, Wb97mV};
use qemicore_dft::grid::GridSettings;
use qemicore_dft::range_separated::{self, Integrals, Job, Reference};
use qemicore_ints::Screening;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::finite_basis::contributed;

fn lithium_hydride(charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0.10, -0.20, 0.05)).expect("atom"),
            Atom::new("H", Point::bohr(1.60, 1.45, 2.05)).expect("atom"),
        ],
        charge,
        multiplicity,
    )
    .expect("molecule")
}

fn bits(mol: &Molecule, reference: Reference) -> [u64; 3] {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", mol).expect("basis");
    let outcome = range_separated::run(
        &ctx,
        Box::new(Wb97mV),
        &Job {
            mol,
            basis: &basis,
            grid: GridSettings {
                radial: MINIMUM_RADIAL,
                angular_degree: MINIMUM_ANGULAR_DEGREE,
                prune: true,
            },
            nonlocal_grid: GridSettings {
                radial: 24,
                angular_degree: 11,
                prune: true,
            },
            integrals: Integrals::Dense,
            screening: Screening { threshold: 0.0 },
            reference,
            scf: contributed::Settings::default().scf,
            guess: None,
        },
    )
    .expect("single point");
    println!(
        "{reference:?}: E = {:.12} [{:#018x}], semilocal {:.12} [{:#018x}], nonlocal {:.12} \
         [{:#018x}]",
        outcome.energy_total,
        outcome.energy_total.to_bits(),
        outcome.evaluation.semilocal,
        outcome.evaluation.semilocal.to_bits(),
        outcome.evaluation.nonlocal,
        outcome.evaluation.nonlocal.to_bits(),
    );
    [
        outcome.energy_total.to_bits(),
        outcome.evaluation.semilocal.to_bits(),
        outcome.evaluation.nonlocal.to_bits(),
    ]
}

#[test]
fn the_restricted_single_point_is_bit_for_bit_what_it_was() {
    let got = bits(&lithium_hydride(0, 1), Reference::Restricted);
    assert_eq!(got, RESTRICTED);
}

#[test]
fn the_unrestricted_single_point_is_bit_for_bit_what_it_was() {
    let got = bits(&lithium_hydride(1, 2), Reference::Unrestricted);
    assert_eq!(got, UNRESTRICTED);
}

/// Total energy, semilocal part, nonlocal part of LiH/6-31G.
const RESTRICTED: [u64; 3] = [
    0xc020_1cc3_dd39_959f,
    0xbff6_75f5_8f67_9b6f,
    0x3f92_2928_b688_918c,
];

/// The same of the doublet cation.
const UNRESTRICTED: [u64; 3] = [
    0xc01f_0308_4251_eadf,
    0xbff5_1587_4586_d253,
    0x3f8c_5ece_1619_a96e,
];
