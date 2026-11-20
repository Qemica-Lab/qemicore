//! Fixtures shared by the integration tests.
#![allow(dead_code)] // Each test binary uses its own subset.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_scf::driver::{FockBuild, ScfSettings};

/// Auxiliary set of every test unless it says otherwise.
pub(crate) const JKFIT: &str = "def2-universal-JKFIT";

/// A crystal from Cartesian lattice vectors and `(Z, Cartesian position)` atoms, in Bohr.
pub(crate) fn crystal(vectors: [[f64; 3]; 3], atoms: &[(u32, [f64; 3])]) -> Crystal {
    let ctx = Ctx::new();
    let lattice = Lattice::new(vectors.map(|v| v.map(Length::bohr))).expect("lattice");
    let sites = atoms
        .iter()
        .map(|&(z, r)| Site {
            z,
            fractional: lattice
                .fractional(Point::bohr(r[0], r[1], r[2]))
                .expect("fractional"),
        })
        .collect();
    Crystal::new(&ctx, lattice, [true; 3], sites).expect("crystal")
}

/// A cubic cell of edge `l`.
pub(crate) fn cube(l: f64) -> [[f64; 3]; 3] {
    [[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]
}

/// The isolated molecule of the same atoms.
pub(crate) fn molecule(atoms: &[(u32, [f64; 3])]) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(z, r)| Atom {
            z,
            position: Point::bohr(r[0], r[1], r[2]),
        })
        .collect();
    Molecule::new(atoms, 0, 1).expect("molecule")
}

/// Molecular RHF energy with the density-fitted Fock build over `auxiliary`,
/// or the exact four-centre build when none is named.
pub(crate) fn molecular_rhf(
    atoms: &[(u32, [f64; 3])],
    basis: &str,
    auxiliary: Option<&'static str>,
) -> f64 {
    let mol = molecule(atoms);
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: auxiliary.map_or(FockBuild::Dense, |auxiliary| FockBuild::DensityFitted {
            auxiliary,
        }),
        ..ScfSettings::default()
    };
    qemicore_scf::rhf::run(&Ctx::new(), &mol, &basis, &MdEngine::new(), settings)
        .expect("molecular RHF")
        .energy_total
}

/// What the molecular code says about the isolated molecule.
pub(crate) struct Isolated {
    /// Density-fitted RHF energy over [`JKFIT`].
    pub(crate) energy: f64,
    /// `Σ_i ⟨i|r²|i⟩ − Σ_ij |⟨i|r|j⟩|²` over the occupied orbitals, in Bohr².
    pub(crate) spread: f64,
    /// Squared dipole moment, in atomic units.
    pub(crate) dipole_squared: f64,
}

/// Energy, occupied-orbital spread and dipole of the isolated molecule, from
/// the molecular SCF and the molecular engine's moment integrals.
pub(crate) fn isolated(atoms: &[(u32, [f64; 3])], basis: &str) -> Isolated {
    use qemicore_ints::{Axis, Derivative, IntegralEngine, OneElectronOperator};
    let mol = molecule(atoms);
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: FockBuild::DensityFitted { auxiliary: JKFIT },
        ..ScfSettings::default()
    };
    let scf = qemicore_scf::rhf::run(&ctx, &mol, &basis, &engine, settings).expect("RHF");
    let (n, occupied) = (basis.n_functions(), scf.n_occupied);
    let expectation = |operator, i: usize, j: usize| {
        let m = engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("moment");
        let mut acc = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                acc += scf.coefficients.get(mu, i) * m.get(mu, nu) * scf.coefficients.get(nu, j);
            }
        }
        acc
    };
    let (mut spread, mut dipole_squared) = (0.0, 0.0);
    for axis in Axis::ALL {
        let mut dipole: f64 = atoms
            .iter()
            .map(|&(z, r)| f64::from(z) * r[axis.index()])
            .sum();
        for i in 0..occupied {
            spread += expectation(OneElectronOperator::SecondMoment(axis, axis), i, i);
            dipole -= 2.0 * expectation(OneElectronOperator::Dipole(axis), i, i);
            for j in 0..occupied {
                spread -= expectation(OneElectronOperator::Dipole(axis), i, j).powi(2);
            }
        }
        dipole_squared += dipole * dipole;
    }
    Isolated {
        energy: scf.energy_total,
        spread,
        dipole_squared,
    }
}

/// A Γ-centred mesh.
pub(crate) fn mesh(divisions: [u32; 3]) -> qemicore_pbc::kpoints::MeshSpec {
    qemicore_pbc::kpoints::MeshSpec {
        divisions,
        centering: qemicore_pbc::kpoints::Centering::Gamma,
        half_shift: [false; 3],
    }
}

/// A triclinic cell holding one H2 molecule and one He atom: closed-shell,
/// insulating, without any point symmetry, so the SCF is not fixed by symmetry.
pub(crate) const SKEW: [[f64; 3]; 3] = [[4.5, 0.0, 0.0], [0.5, 5.0, 0.0], [0.0, 0.7, 5.5]];

/// `n[0] × n[1] × n[2]` copies of a cell: its lattice vectors and atoms.
pub(crate) fn replicate(
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    n: [u32; 3],
) -> ([[f64; 3]; 3], Vec<(u32, [f64; 3])>) {
    let mut out = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let f = [f64::from(i), f64::from(j), f64::from(k)];
                for &(z, r) in atoms {
                    let shifted = [0, 1, 2].map(|c| {
                        r[c] + f[0] * vectors[0][c] + f[1] * vectors[1][c] + f[2] * vectors[2][c]
                    });
                    out.push((z, shifted));
                }
            }
        }
    }
    (
        [0, 1, 2].map(|i| vectors[i].map(|x| x * f64::from(n[i]))),
        out,
    )
}

/// The atoms of [`SKEW`].
pub(crate) fn h2_he() -> Vec<(u32, [f64; 3])> {
    vec![
        (1, [0.3, 0.2, 0.1]),
        (1, [1.3, 0.9, 0.6]),
        (2, [2.9, 3.1, 3.3]),
    ]
}

/// Rock-salt LiH: the primitive fcc cell at the lattice constant `a` in Bohr.
pub(crate) fn lih(a: f64) -> ([[f64; 3]; 3], Vec<(u32, [f64; 3])>) {
    let h = 0.5 * a;
    (
        [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        vec![(3, [0.0, 0.0, 0.0]), (1, [h, h, h])],
    )
}

/// Energy per primitive cell of `n` replicated cells sampled on `divisions`.
pub(crate) fn energy_per_cell(
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    n: [u32; 3],
    divisions: [u32; 3],
    basis: &str,
    settings: &qemicore_gbloch::Settings,
) -> qemicore_gbloch::rhf::RhfResult {
    let ctx = Ctx::new();
    let (v, all) = replicate(vectors, atoms, n);
    let crystal = crystal(v, &all);
    let cell = qemicore_gbloch::Cell::new(&ctx, &crystal, 0, basis, JKFIT).expect("cell");
    let kpoints = qemicore_gbloch::KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
    let mut result = qemicore_gbloch::rhf::run(&ctx, &cell, &kpoints, settings).expect("RHF");
    result.energy_total /= f64::from(n[0] * n[1] * n[2]);
    result
}

/// A compact minimal basis for LiH in a crystal: STO-3G (Hehre, Stewart and
/// Pople, J. Chem. Phys. 51, 2657 (1969), exponents and coefficients as
/// distributed by the Basis Set Exchange) with the most diffuse primitive of
/// the lithium 2s and 2p shells, exponent 0.0480887, left out.
///
/// That primitive reaches thirty Bohr and makes every lattice sum of the
/// rock-salt cell too long for a debug test; leaving it out is the usual
/// treatment of diffuse functions in a solid. This is a test basis: the
/// identities it is used for hold for any basis.
pub(crate) fn lih_compact_basis(atoms: &[(u32, [f64; 3])]) -> BasisSet {
    use qemicore_basis::Shell;
    let mut shells = Vec::new();
    for (index, &(z, r)) in atoms.iter().enumerate() {
        let centre = Point::bohr(r[0], r[1], r[2]);
        if z == 3 {
            let core = vec![16.119_575, 2.936_200_7, 0.794_650_5];
            let weights = [0.154_328_97, 0.535_328_14, 0.444_634_54];
            shells.push(Shell::new(0, core, &weights, centre, index).expect("Li 1s"));
            let valence = vec![0.636_289_7, 0.147_860_1];
            shells.push(
                Shell::new(
                    0,
                    valence.clone(),
                    &[-0.099_967_23, 0.399_512_83],
                    centre,
                    index,
                )
                .expect("Li 2s"),
            );
            shells.push(
                Shell::new(1, valence, &[0.155_916_27, 0.607_683_72], centre, index)
                    .expect("Li 2p"),
            );
        } else {
            let exponents = vec![3.425_250_91, 0.623_913_73, 0.168_855_4];
            let weights = [0.154_328_97, 0.535_328_14, 0.444_634_54];
            shells.push(Shell::new(0, exponents, &weights, centre, index).expect("H 1s"));
        }
    }
    BasisSet {
        shells,
        name: "STO-3G without the diffuse Li primitive".into(),
    }
}

/// A small spherical auxiliary set for the folding identity on LiH: four s,
/// two p and one d primitive per atom, none diffuse enough to be linearly
/// dependent in the rock-salt cell. It is a poor fit and is not used for any
/// energy that is compared with a reference; the identity it tests holds for
/// every auxiliary basis that the metric keeps whole.
pub(crate) fn compact_auxiliary(atoms: &[(u32, [f64; 3])]) -> BasisSet {
    use qemicore_basis::Shell;
    let mut shells = Vec::new();
    for (index, &(_, r)) in atoms.iter().enumerate() {
        let centre = Point::bohr(r[0], r[1], r[2]);
        for exponent in [16.0, 4.0, 1.0, 0.3] {
            shells.push(Shell::new(0, vec![exponent], &[1.0], centre, index).expect("s"));
        }
        for exponent in [2.0, 0.5] {
            shells.push(Shell::new(1, vec![exponent], &[1.0], centre, index).expect("p"));
        }
        shells.push(Shell::new_pure(2, vec![1.0], &[1.0], centre, index).expect("d"));
    }
    BasisSet {
        shells,
        name: "compact test auxiliary".into(),
    }
}

/// [`energy_per_cell`] for rock-salt LiH in [`lih_compact_basis`] and
/// [`compact_auxiliary`].
pub(crate) fn lih_energy_per_cell(
    a: f64,
    n: [u32; 3],
    divisions: [u32; 3],
    settings: &qemicore_gbloch::Settings,
) -> qemicore_gbloch::rhf::RhfResult {
    let ctx = Ctx::new();
    let (vectors, atoms) = lih(a);
    let (v, all) = replicate(vectors, &atoms, n);
    let crystal = crystal(v, &all);
    let basis = lih_compact_basis(&all);
    let auxiliary = compact_auxiliary(&all);
    let cell =
        qemicore_gbloch::Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
    let kpoints = qemicore_gbloch::KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
    let mut result = qemicore_gbloch::rhf::run(&ctx, &cell, &kpoints, settings).expect("RHF");
    result.energy_total /= f64::from(n[0] * n[1] * n[2]);
    result
}

/// Molecular restricted Kohn–Sham with the density-fitted Fock build over
/// [`JKFIT`] and the molecular quadrature of `qemicore_dft` at `grid`.
pub(crate) fn molecular_ks(
    atoms: &[(u32, [f64; 3])],
    basis: &str,
    functional: Box<dyn qemicore_dft::functional::Functional>,
    grid: qemicore_dft::grid::GridSettings,
) -> qemicore_scf::rhf::RhfResult {
    let fock = FockBuild::DensityFitted { auxiliary: JKFIT };
    molecular_ks_with(atoms, basis, functional, grid, fock)
}

/// Molecular restricted Kohn–Sham with the Fock build `fock`.
pub(crate) fn molecular_ks_with(
    atoms: &[(u32, [f64; 3])],
    basis: &str,
    functional: Box<dyn qemicore_dft::functional::Functional>,
    grid: qemicore_dft::grid::GridSettings,
    fock: FockBuild,
) -> qemicore_scf::rhf::RhfResult {
    let ctx = Ctx::new();
    let mol = molecule(atoms);
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let xc = qemicore_dft::contribution::XcContribution::new(&ctx, &mol, &basis, functional, grid)
        .expect("molecular quadrature");
    let settings = ScfSettings {
        convergence: 1e-10,
        fock,
        ..ScfSettings::default()
    };
    qemicore_scf::rhf::run_with(&ctx, &mol, &basis, &MdEngine::new(), settings, Some(&xc))
        .expect("molecular Kohn-Sham")
}

/// An even-tempered spherical auxiliary set, close to complete for the pair
/// densities of a minimal basis on hydrogen: ten s, seven p and five d
/// primitives per atom with exponents in ratio two.
pub(crate) fn even_tempered_auxiliary(atoms: &[(u32, [f64; 3])]) -> BasisSet {
    use qemicore_basis::Shell;
    let mut shells = Vec::new();
    for (index, &(_, r)) in atoms.iter().enumerate() {
        let centre = Point::bohr(r[0], r[1], r[2]);
        for k in 0..10 {
            let exponent = 0.08 * 2.0_f64.powi(k);
            shells.push(Shell::new(0, vec![exponent], &[1.0], centre, index).expect("s"));
        }
        for k in 0..7 {
            let exponent = 0.15 * 2.0_f64.powi(k);
            shells.push(Shell::new(1, vec![exponent], &[1.0], centre, index).expect("p"));
        }
        for k in 0..5 {
            let exponent = 0.3 * 2.0_f64.powi(k);
            shells.push(Shell::new_pure(2, vec![exponent], &[1.0], centre, index).expect("d"));
        }
    }
    BasisSet {
        shells,
        name: "even-tempered test auxiliary".into(),
    }
}

/// `(Ω_I, |μ|²)` of a molecular closed-shell state: the gauge-invariant
/// spread of its occupied orbitals in Bohr² and its squared dipole moment,
/// from the molecular engine's moment integrals.
pub(crate) fn spread_and_dipole(
    atoms: &[(u32, [f64; 3])],
    basis: &str,
    scf: &qemicore_scf::rhf::RhfResult,
) -> (f64, f64) {
    use qemicore_ints::{Axis, Derivative, IntegralEngine, OneElectronOperator};
    let mol = molecule(atoms);
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let (n, occupied) = (basis.n_functions(), scf.n_occupied);
    let expectation = |operator, i: usize, j: usize| {
        let m = engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("moment");
        let mut acc = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                acc += scf.coefficients.get(mu, i) * m.get(mu, nu) * scf.coefficients.get(nu, j);
            }
        }
        acc
    };
    let (mut spread, mut dipole_squared) = (0.0, 0.0);
    for axis in Axis::ALL {
        let mut dipole: f64 = atoms
            .iter()
            .map(|&(z, r)| f64::from(z) * r[axis.index()])
            .sum();
        for i in 0..occupied {
            spread += expectation(OneElectronOperator::SecondMoment(axis, axis), i, i);
            dipole -= 2.0 * expectation(OneElectronOperator::Dipole(axis), i, i);
            for j in 0..occupied {
                spread -= expectation(OneElectronOperator::Dipole(axis), i, j).powi(2);
            }
        }
        dipole_squared += dipole * dipole;
    }
    (spread, dipole_squared)
}

/// A functional with no semilocal part, keeping the fraction `0` of exact
/// exchange: with all of it the cycle is Hartree–Fock, with none Hartree.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Nothing(pub(crate) f64);

impl qemicore_dft::functional::Functional for Nothing {
    fn name(&self) -> &'static str {
        "no functional"
    }

    fn exact_exchange(&self) -> f64 {
        self.0
    }

    fn evaluate(
        &self,
        _density: &qemicore_dft::functional::Density,
    ) -> qemicore_dft::functional::Value {
        qemicore_dft::functional::Value::default()
    }
}

/// A coarse quadrature for identities that hold on any grid.
pub(crate) fn coarse_grid(radial: usize, angular_degree: u32) -> qemicore_dft::grid::GridSettings {
    qemicore_dft::grid::GridSettings {
        radial,
        angular_degree,
        prune: true,
    }
}
