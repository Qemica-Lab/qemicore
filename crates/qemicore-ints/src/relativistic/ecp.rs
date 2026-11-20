//! Native local ECP foundation, not general ECP-enabled chemistry.
//!
//! Assemble `−Σ_A Z_eff,A/r_A` plus purely local Gaussian corrections, with
//! the SAME effective charges driving ion repulsion and valence occupation.
//! Physical atomic identities remain untouched. [`one_center_terms`] adds exact
//! one-centre s/p/d semilocal projectors. [`super::semilocal`] provides bounded
//! multicentre reference quadrature, and [`super::semilocal::general`] the
//! unbounded streamed evaluator with s–f projectors and s–g shells (the path
//! for def2-ECPs). SCF/workflow dispatch of that evaluator is not wired here.
//! [`local_directional_terms`] differentiates the purely local model terms only.
//! Foreign ECP imports remain refused; the native model-file reader does not
//! enable physical basis/ECP data or jobs.

use crate::backend::native::mcmurchie_davidson as md;
use qemicore_basis::{
    BasisSet,
    ecp::{LocalEcp, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, Real},
    reduce::sum,
    workspace::Reservation,
};

pub mod mixed;

/// Assign a purely local model potential to one physical atom.
#[derive(Debug, Clone, Copy)]
pub struct Site<'a> {
    /// Index in the molecule's atom list.
    pub atom: usize,
    /// Validated local model, whose physical Z must match the atom.
    pub potential: &'a LocalEcp,
}

/// Consistent model Hamiltonian terms. Not an SCF result.
#[derive(Debug, Clone)]
pub struct LocalTerms {
    /// Complete effective attraction, including any assembled angular-channel
    /// corrections; not a correction to add to all-electron attraction.
    pub attraction: Matrix<f64>,
    /// Ion-ion repulsion `Σ_(A>B) Z_eff,A Z_eff,B/R_AB`, in Ha.
    pub nuclear_repulsion: f64,
    /// Effective charges in atom order; unassigned atoms retain physical Z.
    pub effective_charges: Vec<u32>,
    /// Explicitly replaced core electron count, separate from frozen-core MP2.
    pub removed_core_electrons: u32,
    /// Valence alpha/beta occupation after subtracting the molecular charge.
    pub occupation: Occupation,
}

/// Model terms and their first Cartesian directional derivatives.
/// [`local_directional_terms`] supplies the purely local contributions;
/// [`super::semilocal::directional_terms`] also adds semilocal projectors.
/// This is not an SCF energy gradient or a force calculation.
#[derive(Debug)]
pub struct LocalDirectionalTerms {
    /// Undifferentiated complete model terms. For [`local_directional_terms`],
    /// these are identical to [`local_terms`].
    pub hamiltonian: LocalTerms,
    /// Derivative of the complete attraction matrix in Ha/Bohr.
    pub attraction_derivative: Matrix<f64>,
    /// Derivative of effective-charge ion repulsion in Ha/Bohr.
    pub nuclear_repulsion_derivative: f64,
}

const DIRECTIONAL_WORKSPACE_BYTES: u64 = 4 << 20;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ecp".into(),
        message: message.into(),
    }
}

/// Assemble a bounded, purely local model without altering the input molecule.
///
/// The basis must already be appropriate for the chosen valence model. This
/// routine does NOT validate a physical basis/ECP pairing. Consumers must use
/// the returned occupation and repulsion together with the returned attraction;
/// calling the ordinary all-electron SCF on a charge-modified molecule is not
/// an ECP calculation and is not supported by this API.
///
/// # Errors
/// Refuses duplicate/mismatched sites, impossible valence spin/charge, invalid
/// geometry/shells, more than 128 atoms/AOs, shells beyond d or 12 primitives,
/// cancellation, memory admission failures and nonfinite computed matrices.
/// No runtime files, foreign chemistry engine or numerical quadrature is used.
#[allow(clippy::too_many_lines)]
pub fn local_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
) -> Result<LocalTerms> {
    ctx.check_cancelled()?;
    if mol.is_empty() || mol.len() > 128 || basis.shells.is_empty() || basis.shells.len() > 128 {
        return Err(invalid(
            "local ECP foundation supports 1..=128 atoms and shells",
        ));
    }
    if mol.atoms.iter().any(|a| {
        !(1..=118).contains(&a.z)
            || [a.position.x, a.position.y, a.position.z]
                .iter()
                .any(|x| !x.is_finite())
    }) {
        return Err(invalid(
            "require physical Z in 1..=118 and finite nuclear coordinates",
        ));
    }
    mol.validate()?;
    mol.nuclear_repulsion()?;
    for shell in &basis.shells {
        if shell.l > 2
            || shell.exponents.is_empty()
            || shell.exponents.len() > 12
            || shell.exponents.len() != shell.coefficients.len()
            || shell.exponents.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || shell.coefficients.iter().any(|x| !x.is_finite())
            || mol
                .atoms
                .get(shell.atom)
                .is_none_or(|a| a.position != shell.center)
        {
            return Err(invalid(
                "require finite s/p/d shells with 1..=12 primitives attached to their atoms",
            ));
        }
    }
    let nbf = basis.n_functions();
    if nbf > 128 {
        return Err(invalid("local ECP foundation is limited to 128 AOs"));
    }
    // The native Boys kernel assumes finite product-centre arguments. Reject
    // finite inputs whose intermediate products overflow BEFORE calling it.
    let max_alpha = basis
        .shells
        .iter()
        .flat_map(|s| &s.exponents)
        .copied()
        .chain(
            sites
                .iter()
                .flat_map(|s| s.potential.terms().iter().map(|t| t.exponent())),
        )
        .fold(0.0_f64, f64::max);
    let max_coordinate = mol
        .atoms
        .iter()
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    // Bound |P-C|² conservatively, including roundoff when a compact molecule
    // is translated far from the origin. A bound on pair separations alone
    // misses overflow in squared product-centre subtraction after rounding.
    let coordinate_bound = 12.0 * max_coordinate * max_coordinate;
    if ![
        coordinate_bound,
        max_alpha * max_alpha,
        3.0 * max_alpha * max_coordinate,
        3.0 * max_alpha * coordinate_bound,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        return Err(invalid(
            "geometry/exponents overflow the native integral range",
        ));
    }
    let mut assigned = vec![None; mol.len()];
    let mut charges: Vec<_> = mol.atoms.iter().map(|a| a.z).collect();
    let mut removed = 0;
    for site in sites {
        let Some(atom) = mol.atoms.get(site.atom) else {
            return Err(invalid("ECP atom index is out of range"));
        };
        if atom.z != site.potential.atomic_number() || assigned[site.atom].is_some() {
            return Err(invalid(
                "ECP sites must be unique and match the physical atomic number",
            ));
        }
        assigned[site.atom] = Some(site.potential);
        charges[site.atom] = site.potential.effective_charge();
        removed += site.potential.core_electrons();
    }
    let electrons = charges.iter().map(|&z| i64::from(z)).sum::<i64>() - i64::from(mol.charge);
    let unpaired = i64::from(mol.multiplicity) - 1;
    if electrons < unpaired || (electrons - unpaired) % 2 != 0 {
        return Err(invalid(
            "molecular charge/multiplicity is impossible after core replacement",
        ));
    }
    let occupation = Occupation {
        alpha: usize::try_from(i64::midpoint(electrons, unpaired))
            .map_err(|_| invalid("valence occupation overflow"))?,
        beta: usize::try_from((electrons - unpaired) / 2)
            .map_err(|_| invalid("valence occupation overflow"))?,
    };
    // Bounded s/p/d shell scratch plus the returned matrix are simultaneously
    // admitted. The scope releases its reservation even on an early error.
    let _memory = Reservation::new(ctx, (1 << 20) + (nbf * nbf * size_of::<f64>()) as u64)?;
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let mut repulsion = Vec::new();
    for i in 0..mol.len() {
        for j in 0..i {
            repulsion.push(
                f64::from(charges[i]) * f64::from(charges[j])
                    / mol.atoms[i].position.distance(&mol.atoms[j].position),
            );
        }
    }
    let nuclear_repulsion = sum(&repulsion);
    let attraction = attraction_at(ctx, basis, &assigned, &charges, &positions)?;
    ctx.check_cancelled()?;
    if !attraction.all_finite() || !nuclear_repulsion.is_finite() {
        return Err(invalid("nonfinite local ECP Hamiltonian"));
    }
    Ok(LocalTerms {
        attraction,
        nuclear_repulsion,
        effective_charges: charges,
        removed_core_electrons: removed,
        occupation,
    })
}

// Shared f64/Dual assembly: identical site order, component normalization,
// pure transforms and complete (not delta) effective-charge attraction.
// The shell kernels beneath have no error channel, so a scalar nested deeper
// than the Boys or the inverse-square ladder is certified to is refused here.
fn attraction_at<R: Real>(
    ctx: &Ctx,
    basis: &BasisSet,
    assigned: &[Option<&LocalEcp>],
    charges: &[u32],
    positions: &[[R; 3]],
) -> Result<Matrix<R>> {
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    md::INVERSE_SQUARE_CERTIFICATE.admit::<R>()?;
    let nbf = basis.n_functions();
    let nuclei: Vec<_> = charges
        .iter()
        .zip(positions)
        .map(|(&z, &p)| (f64::from(z), p))
        .collect();
    let offsets = basis.shell_offsets();
    let mut attraction = Matrix::zeros(nbf, nbf);
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            ctx.check_cancelled()?;
            let mut block = md::nuclear_at(si, sj, positions[si.atom], positions[sj.atom], &nuclei);
            // Atom order, independent of the ordering of the assignment list.
            for (atom, potential) in assigned.iter().enumerate() {
                if let Some(potential) = potential {
                    for &term in potential.terms() {
                        ctx.check_cancelled()?;
                        let correction = md::local_gaussian_at(
                            si,
                            sj,
                            [positions[si.atom], positions[sj.atom], positions[atom]],
                            term,
                        );
                        for (value, delta) in block.iter_mut().zip(correction) {
                            *value += delta;
                        }
                    }
                }
            }
            for mu in 0..si.size() {
                for nu in 0..sj.size() {
                    let value = block[mu * sj.size() + nu];
                    attraction.set(offsets[i] + mu, offsets[j] + nu, value);
                    attraction.set(offsets[j] + nu, offsets[i] + mu, value);
                }
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(attraction)
}

/// Differentiate a purely local model along one Cartesian displacement.
///
/// `direction` supplies one dimensionless three-component seed per physical
/// atom: `R_A(t) = R_A + t direction_A`, with `t` in Bohr. AO centres and local
/// potentials move with their atoms; exponents, coefficients, core counts and
/// occupations stay fixed. No finite differences or runtime quadrature are used.
/// The value bundle preserves [`local_terms`] arithmetic and bookkeeping.
///
/// This does not include kinetic/overlap derivatives, density or Pulay response,
/// or semilocal projectors, and must not be presented as an ECP energy gradient.
/// No physical basis/ECP pairing is validated and no SCF job is enabled.
///
/// # Errors
/// All [`local_terms`] refusals apply. Seeds must match the atom count, be finite,
/// and have component magnitudes at most one (rescale a larger direction).
/// Reserves 4 MiB for dual scratch and retained matrices, in addition to the
/// temporary local-value reservation. Returns `NUMERIC` for nonfinite derivative
/// arithmetic; cancellation and memory failures release all reservations.
pub fn local_directional_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
) -> Result<LocalDirectionalTerms> {
    ctx.check_cancelled()?;
    if direction.len() != mol.len()
        || direction
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || x.abs() > 1.0)
    {
        return Err(invalid(
            "require one finite Cartesian seed per atom, each component in [-1,1]",
        ));
    }
    // Covers three retained nbf² f64/Dual matrices, pairwise repulsion scratch,
    // positions and bounded s/p/d kernel arrays (at most 128 atoms/AOs).
    let _memory = Reservation::new(ctx, DIRECTIONAL_WORKSPACE_BYTES)?;
    let hamiltonian = local_terms(ctx, mol, basis, sites)?;
    // local_terms validated mutable shells and sites before indexing either.
    let mut assigned = vec![None; mol.len()];
    for site in sites {
        assigned[site.atom] = Some(site.potential);
    }
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .zip(direction)
        .map(|(atom, seed)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            [0, 1, 2].map(|d| Dual {
                value: p[d],
                derivative: seed[d],
            })
        })
        .collect();
    let dual = attraction_at(
        ctx,
        basis,
        &assigned,
        &hamiltonian.effective_charges,
        &positions,
    )?;
    let nbf = basis.n_functions();
    let mut attraction_derivative = Matrix::zeros(nbf, nbf);
    for i in 0..nbf {
        for j in 0..nbf {
            let entry = dual.get(i, j);
            if !entry.value.is_finite() || !entry.derivative.is_finite() {
                return Err(directional_numeric());
            }
            attraction_derivative.set(i, j, entry.derivative);
        }
    }
    // Stable chain rule -Z_i Z_j (u_ij dot d_ij) / R_ij². Avoid forming R³
    // or squaring a tiny R: both overflow/underflow sooner than the result.
    let mut repulsion = Vec::new();
    for i in 0..mol.len() {
        ctx.check_cancelled()?;
        for j in 0..i {
            let distance = mol.atoms[i].position.distance(&mol.atoms[j].position);
            let radial = sum(&[0, 1, 2].map(|d| {
                ((positions[i][d].value - positions[j][d].value) / distance)
                    * (direction[i][d] - direction[j][d])
            }));
            repulsion.push(
                -f64::from(hamiltonian.effective_charges[i])
                    * f64::from(hamiltonian.effective_charges[j])
                    * radial
                    / distance
                    / distance,
            );
        }
    }
    let nuclear_repulsion_derivative = sum(&repulsion);
    ctx.check_cancelled()?;
    if !nuclear_repulsion_derivative.is_finite() {
        return Err(directional_numeric());
    }
    Ok(LocalDirectionalTerms {
        hamiltonian,
        attraction_derivative,
        nuclear_repulsion_derivative,
    })
}

fn directional_numeric() -> QError {
    QError::Numeric {
        operation: "ecp::local_directional_terms".into(),
        message: "nonfinite local model derivative".into(),
    }
}

/// Assemble a semilocal model on ONE atom, with every AO centred on that atom.
///
/// Returns the same complete Hamiltonian/occupation bundle as [`local_terms`],
/// adding `Σ_l (U_l−U_local) P_l` in canonical channel order. No channel sign is
/// inferred and the local potential is not subtracted a second time. This is
/// an atomic foundation API, not general ECP-enabled SCF or a gradient routine.
///
/// # Errors
/// In addition to [`local_terms`] refusals, rejects molecules with other than
/// one atom, displaced shells, and overflow-prone/nonfinite channel integrals.
/// These restrictions apply even to empty or zero-valued channel lists.
pub fn one_center_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
) -> Result<LocalTerms> {
    ctx.check_cancelled()?;
    if mol.len() != 1 {
        return Err(invalid(
            "semilocal projector foundation requires exactly one atom",
        ));
    }
    super::semilocal::require_spd_channels(model)?;
    if model
        .channels()
        .iter()
        .flat_map(qemicore_basis::ecp::ProjectorChannel::corrections)
        .any(|t| !(t.exponent() * t.exponent()).is_finite())
    {
        return Err(invalid(
            "semilocal channel exponents overflow the native integral range",
        ));
    }
    // Reuse all physical-identity, basis-centre, charge/spin and range checks.
    let mut out = local_terms(
        ctx,
        mol,
        basis,
        &[Site {
            atom: 0,
            potential: model.local(),
        }],
    )?;
    let nbf = basis.n_functions();
    let _memory = Reservation::new(ctx, (1 << 20) + (nbf * nbf * size_of::<f64>()) as u64)?;
    let offsets = basis.shell_offsets();
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            for channel in model.channels() {
                for term in channel.corrections() {
                    ctx.check_cancelled()?;
                    let block = md::one_center_projector(
                        si,
                        sj,
                        channel.l(),
                        term.power(),
                        term.exponent(),
                        term.coefficient(),
                    );
                    for mu in 0..si.size() {
                        for nu in 0..sj.size() {
                            // For a diagonal shell, visit each AO pair once.
                            if i == j && nu > mu {
                                continue;
                            }
                            let row = offsets[i] + mu;
                            let col = offsets[j] + nu;
                            let value = out.attraction.get(row, col) + block[mu * sj.size() + nu];
                            out.attraction.set(row, col, value);
                            out.attraction.set(col, row, value);
                        }
                    }
                }
            }
        }
    }
    ctx.check_cancelled()?;
    if !out.attraction.all_finite() {
        return Err(invalid("nonfinite semilocal ECP Hamiltonian"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    use qemicore_basis::ecp::GaussianTerm;
    use qemicore_mol::io::{Format, parse};

    fn directional_fixture(pure: bool) -> (Molecule, BasisSet) {
        let mol = parse("2\n\nNa 0.1 -0.2 0.3\nH 0.8 0.4 -0.5\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet {
            name: "synthetic directional s/p/d".into(),
            shells: (0..2)
                .flat_map(|atom| {
                    let center = mol.atoms[atom].position;
                    (0..=2).map(move |l| {
                        let mut shell = qemicore_basis::Shell::new(
                            l,
                            vec![0.8, 0.35],
                            &[0.7, -0.2],
                            center,
                            atom,
                        )
                        .unwrap();
                        shell.pure = pure;
                        shell
                    })
                })
                .collect(),
        };
        (mol, basis)
    }

    fn displaced(
        mol: &Molecule,
        basis: &BasisSet,
        direction: &[[f64; 3]],
        step: f64,
    ) -> (Molecule, BasisSet) {
        let mut mol = mol.clone();
        let mut basis = basis.clone();
        for (atom, seed) in mol.atoms.iter_mut().zip(direction) {
            atom.position.x += step * seed[0];
            atom.position.y += step * seed[1];
            atom.position.z += step * seed[2];
        }
        for shell in &mut basis.shells {
            shell.center = mol.atoms[shell.atom].position;
        }
        (mol, basis)
    }

    fn assert_directional_fd(
        mol: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        direction: &[[f64; 3]],
    ) {
        let ctx = Ctx::new().with_memory_limit(6 << 20);
        let got = local_directional_terms(&ctx, mol, basis, sites, direction).unwrap();
        let value = local_terms(&ctx, mol, basis, sites).unwrap();
        let step = 2e-5;
        let (plus_mol, plus_basis) = displaced(mol, basis, direction, step);
        let (minus_mol, minus_basis) = displaced(mol, basis, direction, -step);
        let plus = local_terms(&ctx, &plus_mol, &plus_basis, sites).unwrap();
        let minus = local_terms(&ctx, &minus_mol, &minus_basis, sites).unwrap();
        for i in 0..basis.n_functions() {
            for j in 0..basis.n_functions() {
                assert_eq!(
                    got.hamiltonian.attraction.get(i, j).to_bits(),
                    value.attraction.get(i, j).to_bits()
                );
                let derivative = got.attraction_derivative.get(i, j);
                let fd = (plus.attraction.get(i, j) - minus.attraction.get(i, j)) / (2.0 * step);
                assert!(
                    (derivative - fd).abs() < 3e-8,
                    "({i},{j}): AD={derivative:e}, FD={fd:e}"
                );
                assert_eq!(
                    derivative.to_bits(),
                    got.attraction_derivative.get(j, i).to_bits()
                );
            }
        }
        assert_eq!(
            got.hamiltonian.nuclear_repulsion.to_bits(),
            value.nuclear_repulsion.to_bits()
        );
        let fd = (plus.nuclear_repulsion - minus.nuclear_repulsion) / (2.0 * step);
        assert!((got.nuclear_repulsion_derivative - fd).abs() < 3e-8);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn local_directional_all_powers_and_pure_cartesian_shells_match_displacements() {
        let direction = [[0.3, -0.2, 0.5], [-0.1, 0.4, -0.2]];
        for pure in [false, true] {
            let (mol, basis) = directional_fixture(pure);
            for power in [-2, -1, 0, 2] {
                let model =
                    LocalEcp::new(11, 10, vec![GaussianTerm::new(power, 0.6, 0.4).unwrap()])
                        .unwrap();
                let second =
                    LocalEcp::new(1, 0, vec![GaussianTerm::new(power, 0.45, -0.2).unwrap()])
                        .unwrap();
                let sites = [
                    Site {
                        atom: 0,
                        potential: &model,
                    },
                    Site {
                        atom: 1,
                        potential: &second,
                    },
                ];
                assert_directional_fd(&mol, &basis, &sites, &direction);
                let got =
                    local_directional_terms(&Ctx::new(), &mol, &basis, &sites, &direction).unwrap();
                assert_eq!(got.hamiltonian.effective_charges, vec![1, 1]);
                assert_eq!(got.hamiltonian.removed_core_electrons, 10);
                assert_eq!(
                    (
                        got.hamiltonian.occupation.alpha,
                        got.hamiltonian.occupation.beta
                    ),
                    (1, 1)
                );
                assert_eq!(mol.atoms[0].z, 11);
                assert_eq!(mol.n_electrons().unwrap(), 12);
            }
            assert_directional_fd(&mol, &basis, &[], &direction);
        }
    }

    #[test]
    fn local_directional_translation_zero_and_linearity() {
        let (mol, basis) = directional_fixture(true);
        let model = LocalEcp::new(
            11,
            10,
            [-2, -1, 0, 2]
                .map(|p| GaussianTerm::new(p, 0.6, 0.2).unwrap())
                .to_vec(),
        )
        .unwrap();
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        for seed in [[0.0; 3], [0.2, -0.3, 0.4]] {
            let got =
                local_directional_terms(&Ctx::new(), &mol, &basis, &sites, &[seed; 2]).unwrap();
            for &x in got.attraction_derivative.as_slice() {
                assert!(x.abs() < 2e-13);
            }
            assert_eq!(got.nuclear_repulsion_derivative.abs().to_bits(), 0);
        }
        let a = [[0.2, -0.1, 0.3], [0.0; 3]];
        let b = [[0.0; 3], [-0.1, 0.4, 0.2]];
        let ab = [a[0], b[1]];
        let eval =
            |d: &[[f64; 3]]| local_directional_terms(&Ctx::new(), &mol, &basis, &sites, d).unwrap();
        let (a, b, ab) = (eval(&a), eval(&b), eval(&ab));
        for ((&x, &y), &z) in a
            .attraction_derivative
            .as_slice()
            .iter()
            .zip(b.attraction_derivative.as_slice())
            .zip(ab.attraction_derivative.as_slice())
        {
            assert!((x + y - z).abs() < 2e-13);
        }
        assert!(
            (a.nuclear_repulsion_derivative + b.nuclear_repulsion_derivative
                - ab.nuclear_repulsion_derivative)
                .abs()
                < 1e-14
        );
    }

    #[test]
    fn local_directional_moving_potential_without_its_own_aos() {
        let (mol, mut basis) = directional_fixture(false);
        basis.shells.retain(|s| s.atom == 1);
        let model = LocalEcp::new(
            11,
            10,
            [-2, -1, 0, 2]
                .map(|p| GaussianTerm::new(p, 0.6, -0.3).unwrap())
                .to_vec(),
        )
        .unwrap();
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        assert_directional_fd(&mol, &basis, &sites, &[[0.2, 0.5, -0.1], [0.0; 3]]);
    }

    #[test]
    fn local_directional_site_order_and_thread_bits() {
        let (mol, basis) = directional_fixture(true);
        let model = LocalEcp::new(11, 10, vec![GaussianTerm::new(-2, 0.6, 0.2).unwrap()]).unwrap();
        let second = LocalEcp::new(1, 0, vec![GaussianTerm::new(2, 0.5, -0.1).unwrap()]).unwrap();
        let mut sites = [
            Site {
                atom: 0,
                potential: &model,
            },
            Site {
                atom: 1,
                potential: &second,
            },
        ];
        let direction = [[0.2, 0.5, -0.1], [-0.3, 0.0, 0.2]];
        let bits = |out: LocalDirectionalTerms| {
            let mut bits: Vec<_> = out
                .attraction_derivative
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            bits.extend(
                out.hamiltonian
                    .attraction
                    .as_slice()
                    .iter()
                    .map(|x| x.to_bits()),
            );
            bits.push(out.nuclear_repulsion_derivative.to_bits());
            bits
        };
        let expected =
            bits(local_directional_terms(&Ctx::new(), &mol, &basis, &sites, &direction).unwrap());
        for threads in [1, 2, 4] {
            sites.reverse();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| {
                local_directional_terms(&Ctx::new(), &mol, &basis, &sites, &direction).unwrap()
            });
            assert_eq!(bits(got), expected);
        }
    }

    #[test]
    fn local_directional_refusals_release_workspace() {
        let (mol, basis) = directional_fixture(false);
        let ctx = Ctx::new().with_memory_limit(6 << 20);
        for bad in [
            vec![],
            vec![[0.0; 3]],
            vec![[f64::NAN, 0.0, 0.0]; 2],
            vec![[f64::INFINITY, 0.0, 0.0]; 2],
            vec![[1.01, 0.0, 0.0]; 2],
        ] {
            assert_eq!(
                local_directional_terms(&ctx, &mol, &basis, &[], &bad)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut malformed = basis.clone();
        malformed.shells[0].atom = usize::MAX;
        assert!(local_directional_terms(&ctx, &mol, &malformed, &[], &[[0.0; 3]; 2]).is_err());
        assert_eq!(ctx.memory().used(), 0);
        for limit in [1, DIRECTIONAL_WORKSPACE_BYTES] {
            let ctx = Ctx::new().with_memory_limit(limit);
            assert_eq!(
                local_directional_terms(&ctx, &mol, &basis, &[], &[[0.0; 3]; 2])
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        ctx.cancel_token().cancel();
        assert_eq!(
            local_directional_terms(&ctx, &mol, &basis, &[], &[[0.0; 3]; 2])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn local_directional_nonfinite_tangent_refused_even_when_value_is_finite() {
        let (mut mol, _) = directional_fixture(false);
        mol.atoms[0].position = qemicore_mol::Point::bohr(0.0, 0.0, 0.0);
        mol.atoms[1].position = qemicore_mol::Point::bohr(0.001, 0.0, 0.0);
        let basis = BasisSet {
            name: "synthetic derivative overflow".into(),
            shells: (0..2)
                .map(|atom| {
                    qemicore_basis::Shell::new(0, vec![1e6], &[1.0], mol.atoms[atom].position, atom)
                        .unwrap()
                })
                .collect(),
        };
        // The value's prefactor is finite, but its dual product with the
        // exponential tangent overflows before the small volume factor.
        let model = LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 1e6, 1e298).unwrap()]).unwrap();
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        let ctx = Ctx::new().with_memory_limit(6 << 20);
        assert!(
            local_terms(&ctx, &mol, &basis, &sites)
                .unwrap()
                .attraction
                .all_finite()
        );
        let error =
            local_directional_terms(&ctx, &mol, &basis, &sites, &[[1.0, 0.0, 0.0], [0.0; 3]])
                .unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn native_ecp_file_round_trip_preserves_the_complete_model_hamiltonian() {
        use qemicore_basis::{
            ecp::ProjectorChannel,
            ecp_format::{self, EcpFile, Provenance},
            loader,
        };
        let mol = parse("1\n\nHe 0 0 0\n", Format::Xyz, 0, 1).unwrap();
        let basis_file = loader::builtin_sto3g().unwrap();
        let basis = basis_file.instantiate(&mol).unwrap();
        let corrections = [-2, -1, 0, 2]
            .iter()
            .map(|&power| GaussianTerm::new(power, 0.6, -0.2).unwrap())
            .collect();
        let model = SemilocalEcp::new(
            LocalEcp::new(2, 0, vec![GaussianTerm::new(0, 0.7, 0.3).unwrap()]).unwrap(),
            vec![ProjectorChannel::new(0, corrections).unwrap()],
        )
        .unwrap();
        let file = EcpFile::new(
            "synthetic round-trip test".into(),
            Provenance {
                upstream: "Qemicore synthetic tests".into(),
                upstream_version: "1".into(),
                citation: "model identity test, not physical data".into(),
                license: "MIT OR Apache-2.0".into(),
            },
            model.clone(),
            &basis_file,
        )
        .unwrap();
        let restored =
            ecp_format::load_str("embedded-model.qecp", &file.render().unwrap()).unwrap();
        restored
            .verify_basis("embedded-basis.qbas", &basis_file)
            .unwrap();
        let got = one_center_terms(&Ctx::new(), &mol, &basis, restored.model()).unwrap();
        let want = one_center_terms(&Ctx::new(), &mol, &basis, &model).unwrap();
        assert_eq!(
            got.attraction.get(0, 0).to_bits(),
            want.attraction.get(0, 0).to_bits()
        );
        assert_eq!(got.effective_charges, want.effective_charges);
        assert_eq!(got.removed_core_electrons, want.removed_core_electrons);
        assert_eq!(
            (got.occupation.alpha, got.occupation.beta),
            (want.occupation.alpha, want.occupation.beta)
        );
        assert_eq!(
            got.nuclear_repulsion.to_bits(),
            want.nuclear_repulsion.to_bits()
        );
    }

    #[test]
    fn one_center_complete_channels_recover_local_operator_and_core_bookkeeping() {
        use qemicore_basis::{Shell, ecp::ProjectorChannel};
        let mol = parse("1\n\nNa 0 0 0\n", Format::Xyz, 0, 2).unwrap();
        let basis = BasisSet {
            name: "synthetic-s-p-d".into(),
            shells: (0..=2)
                .map(|l| {
                    Shell::new(l, vec![0.8, 0.3], &[0.6, 0.4], mol.atoms[0].position, 0).unwrap()
                })
                .collect(),
        };
        let reference = GaussianTerm::new(0, 0.5, 0.2).unwrap();
        let corrections = vec![
            GaussianTerm::new(-2, 0.7, -0.4).unwrap(),
            GaussianTerm::new(2, 0.6, 0.3).unwrap(),
        ];
        let local = LocalEcp::new(11, 10, vec![reference]).unwrap();
        let channels: Vec<_> = (0..=2)
            .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
            .collect();
        let model = SemilocalEcp::new(local.clone(), channels.clone()).unwrap();
        let mut all = vec![reference];
        all.extend(corrections);
        let equivalent = LocalEcp::new(11, 10, all).unwrap();
        let ctx = Ctx::new().with_memory_limit(2 << 20);
        let got = one_center_terms(&ctx, &mol, &basis, &model).unwrap();
        let want = local_terms(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &equivalent,
            }],
        )
        .unwrap();
        for i in 0..basis.n_functions() {
            for j in 0..basis.n_functions() {
                assert!((got.attraction.get(i, j) - want.attraction.get(i, j)).abs() < 1e-12);
                assert_eq!(
                    got.attraction.get(i, j).to_bits(),
                    got.attraction.get(j, i).to_bits()
                );
            }
        }
        assert_eq!((got.occupation.alpha, got.occupation.beta), (1, 0));
        assert_eq!(got.removed_core_electrons, 10);
        assert_eq!(got.effective_charges, vec![1]);
        assert_eq!(got.nuclear_repulsion.to_bits(), 0);
        assert_eq!(mol.n_electrons().unwrap(), 11);
        assert_eq!(ctx.memory().used(), 0);
        let baseline: Vec<_> = (0..basis.n_functions())
            .flat_map(|i| (0..basis.n_functions()).map(move |j| (i, j)))
            .map(|(i, j)| got.attraction.get(i, j).to_bits())
            .collect();
        for threads in [1, 2, 4] {
            let mut reversed = channels.clone();
            reversed.reverse();
            let model = SemilocalEcp::new(local.clone(), reversed).unwrap();
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| one_center_terms(&Ctx::new(), &mol, &basis, &model).unwrap());
            let bits: Vec<_> = (0..basis.n_functions())
                .flat_map(|i| (0..basis.n_functions()).map(move |j| (i, j)))
                .map(|(i, j)| actual.attraction.get(i, j).to_bits())
                .collect();
            assert_eq!(baseline, bits);
        }
    }

    #[test]
    fn one_center_empty_channels_recover_local_bits_and_signed_s_channel_is_additive() {
        use qemicore_basis::ecp::ProjectorChannel;
        let mol = parse("1\n\nHe 0 0 0\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let local = LocalEcp::new(2, 0, vec![GaussianTerm::new(0, 0.5, 0.2).unwrap()]).unwrap();
        let base = local_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &local,
            }],
        )
        .unwrap();
        let empty = SemilocalEcp::new(local.clone(), vec![]).unwrap();
        assert_eq!(
            one_center_terms(&Ctx::new(), &mol, &basis, &empty)
                .unwrap()
                .attraction
                .get(0, 0)
                .to_bits(),
            base.attraction.get(0, 0).to_bits()
        );
        for coefficient in [-0.4, 0.0, 0.4] {
            let model = SemilocalEcp::new(
                local.clone(),
                vec![
                    ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.6, coefficient).unwrap()])
                        .unwrap(),
                ],
            )
            .unwrap();
            let got = one_center_terms(&Ctx::new(), &mol, &basis, &model).unwrap();
            let delta = got.attraction.get(0, 0) - base.attraction.get(0, 0);
            if coefficient.abs() > 0.0 {
                assert!(delta * coefficient > 0.0);
            } else {
                assert_eq!(delta.abs().to_bits(), 0);
            }
        }
    }

    #[test]
    fn one_center_projector_refusals_do_not_drop_channels_or_leak_memory() {
        use qemicore_basis::ecp::ProjectorChannel;
        let mol = parse("1\n\nHe 0 0 0\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let local = LocalEcp::new(2, 0, vec![]).unwrap();
        let model = SemilocalEcp::new(local.clone(), vec![]).unwrap();
        let multi = parse("2\n\nHe 0 0 0\nHe 0 0 2\n", Format::Xyz, 0, 1).unwrap();
        assert!(
            one_center_terms(
                &Ctx::new(),
                &multi,
                &BasisSet::build("STO-3G", &multi).unwrap(),
                &model
            )
            .is_err()
        );
        let mut bad = basis.clone();
        bad.shells[0].center.x += 0.1;
        assert!(one_center_terms(&Ctx::new(), &mol, &bad, &model).is_err());
        bad = basis.clone();
        bad.shells[0].l = 3;
        assert!(one_center_terms(&Ctx::new(), &mol, &bad, &model).is_err());
        let wrong = SemilocalEcp::new(LocalEcp::new(3, 0, vec![]).unwrap(), vec![]).unwrap();
        assert!(one_center_terms(&Ctx::new(), &mol, &basis, &wrong).is_err());
        let ctx = Ctx::new().with_memory_limit(1);
        assert_eq!(
            one_center_terms(&ctx, &mol, &basis, &model)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            one_center_terms(&ctx, &mol, &basis, &model)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        for (exponent, coefficient) in [(f64::MAX, 1.0), (0.6, f64::MAX)] {
            let channel = ProjectorChannel::new(
                0,
                vec![GaussianTerm::new(0, exponent, coefficient).unwrap(); 16],
            )
            .unwrap();
            let model = SemilocalEcp::new(local.clone(), vec![channel]).unwrap();
            let ctx = Ctx::new().with_memory_limit(2 << 20);
            assert_eq!(
                one_center_terms(&ctx, &mol, &basis, &model)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn empty_assignments_recover_the_all_electron_hamiltonian() {
        let ctx = Ctx::new();
        let mol = parse(
            "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
            Format::Xyz,
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let actual = local_terms(&ctx, &mol, &basis, &[]).unwrap();
        let expected = MdEngine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )
            .unwrap();
        for i in 0..basis.n_functions() {
            for j in 0..basis.n_functions() {
                assert!((actual.attraction.get(i, j) - expected.get(i, j)).abs() < 1e-13);
            }
        }
        assert_eq!(
            actual.nuclear_repulsion.to_bits(),
            mol.nuclear_repulsion().unwrap().to_bits()
        );
        assert_eq!(actual.occupation.alpha, 5);
        assert_eq!(actual.occupation.beta, 5);
        assert_eq!(actual.removed_core_electrons, 0);
    }

    #[test]
    fn the_same_effective_charge_drives_all_three_parts_without_changing_atoms() {
        let ctx = Ctx::new();
        // Synthetic bare local core: a bookkeeping test, NOT a fitted Na ECP.
        let model = LocalEcp::new(11, 10, vec![]).unwrap();
        let mol = parse("1\n\nNa 0 0 0\n", Format::Xyz, 0, 2).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let actual = local_terms(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &model,
            }],
        )
        .unwrap();
        let expected = MdEngine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )
            .unwrap();
        for i in 0..basis.n_functions() {
            for j in 0..basis.n_functions() {
                assert!((11.0 * actual.attraction.get(i, j) - expected.get(i, j)).abs() < 1e-10);
            }
        }
        assert_eq!(actual.effective_charges, vec![1]);
        assert_eq!(actual.removed_core_electrons, 10);
        assert_eq!((actual.occupation.alpha, actual.occupation.beta), (1, 0));
        assert_eq!(mol.atoms[0].z, 11);
        assert_eq!(mol.n_electrons().unwrap(), 11);

        for (charge, mult, want) in [(0, 1, (1, 1)), (1, 2, (1, 0))] {
            let mol = parse("2\n\nNa 0 0 0\nH 0 0 1.7\n", Format::Xyz, charge, mult).unwrap();
            let basis = BasisSet::build("STO-3G", &mol).unwrap();
            let actual = local_terms(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &model,
                }],
            )
            .unwrap();
            assert_eq!(actual.effective_charges, vec![1, 1]);
            assert!(
                (actual.nuclear_repulsion
                    - 1.0 / mol.atoms[0].position.distance(&mol.atoms[1].position))
                .abs()
                    < 1e-14
            );
            assert_eq!((actual.occupation.alpha, actual.occupation.beta), want);
        }
    }

    #[test]
    fn invalid_assignments_valence_states_and_budgets_are_refused() {
        let model = LocalEcp::new(11, 10, vec![]).unwrap();
        let oxygen = LocalEcp::new(8, 2, vec![]).unwrap();
        let mol = parse("2\n\nNa 0 0 0\nH 0 0 1.7\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let site = Site {
            atom: 0,
            potential: &model,
        };
        for sites in [
            vec![site, site],
            vec![Site { atom: 2, ..site }],
            vec![Site {
                atom: 0,
                potential: &oxygen,
            }],
        ] {
            assert!(local_terms(&Ctx::new(), &mol, &basis, &sites).is_err());
        }
        for (charge, mult) in [(3, 2), (0, 5)] {
            let mut bad = mol.clone();
            bad.charge = charge;
            bad.multiplicity = mult;
            assert!(local_terms(&Ctx::new(), &bad, &basis, &[site]).is_err());
        }
        let ctx = Ctx::new().with_memory_limit(1);
        assert_eq!(
            local_terms(&ctx, &mol, &basis, &[site]).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            local_terms(&ctx, &mol, &basis, &[site]).unwrap_err().code(),
            "CANCELLED"
        );
        let mut bad = basis.clone();
        bad.shells[0].center.x += 0.1;
        assert!(local_terms(&Ctx::new(), &mol, &bad, &[site]).is_err());
        bad = basis.clone();
        bad.shells[0].l = 3;
        assert!(local_terms(&Ctx::new(), &mol, &bad, &[site]).is_err());
        bad = basis.clone();
        bad.shells[0].exponents[0] = f64::MAX;
        assert!(local_terms(&Ctx::new(), &mol, &bad, &[site]).is_err());
        let mut bad_mol = mol.clone();
        bad_mol.atoms[0].z = u32::MAX;
        assert!(local_terms(&Ctx::new(), &bad_mol, &basis, &[site]).is_err());
        bad_mol = mol.clone();
        bad_mol.atoms[0].position.x = f64::MAX;
        bad = basis.clone();
        for shell in &mut bad.shells {
            if shell.atom == 0 {
                shell.center = bad_mol.atoms[0].position;
            }
        }
        assert!(local_terms(&Ctx::new(), &bad_mol, &bad, &[site]).is_err());
        let mut distant_atom = parse("1\n\nNa 0 0 0\n", Format::Xyz, 0, 2).unwrap();
        distant_atom.atoms[0].position.x = 1e200;
        let mut diffuse = BasisSet::build("STO-3G", &distant_atom).unwrap();
        for shell in &mut diffuse.shells {
            shell.exponents.fill(1e-300);
        }
        assert!(local_terms(&Ctx::new(), &distant_atom, &diffuse, &[site]).is_err());
    }

    #[test]
    fn local_corrections_are_symmetric_and_assignment_and_thread_order_independent() {
        let mol = parse("2\n\nH 0 0 0\nH 0.1 0.2 0.74\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("6-31G", &mol).unwrap();
        let model = LocalEcp::new(
            1,
            0,
            vec![
                GaussianTerm::new(0, 0.7, -0.4).unwrap(),
                GaussianTerm::new(2, 1.2, 0.3).unwrap(),
                GaussianTerm::new(-1, 0.9, 0.2).unwrap(),
                GaussianTerm::new(-2, 0.8, -0.1).unwrap(),
            ],
        )
        .unwrap();
        let run = |threads, reverse| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut sites = [
                        Site {
                            atom: 0,
                            potential: &model,
                        },
                        Site {
                            atom: 1,
                            potential: &model,
                        },
                    ];
                    if reverse {
                        sites.reverse();
                    }
                    let ctx = Ctx::new().with_memory_limit(2 << 20);
                    let out = local_terms(&ctx, &mol, &basis, &sites).unwrap();
                    assert_eq!(ctx.memory().used(), 0);
                    let mut bits = Vec::new();
                    for i in 0..basis.n_functions() {
                        for j in 0..basis.n_functions() {
                            assert_eq!(
                                out.attraction.get(i, j).to_bits(),
                                out.attraction.get(j, i).to_bits()
                            );
                            bits.push(out.attraction.get(i, j).to_bits());
                        }
                    }
                    bits
                })
        };
        let baseline = run(1, false);
        for threads in [1, 2, 4] {
            assert_eq!(baseline, run(threads, true));
        }
        let base = local_terms(&Ctx::new(), &mol, &basis, &[]).unwrap();
        let corrected = local_terms(
            &Ctx::new(),
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &model,
            }],
        )
        .unwrap();
        assert!((base.attraction.get(0, 0) - corrected.attraction.get(0, 0)).abs() > 1e-3);
    }

    #[test]
    fn screened_coulomb_assembly_has_raw_sign_and_does_not_change_core_bookkeeping() {
        singular_assembly_preserves_bookkeeping(-1);
    }

    #[test]
    fn inverse_square_assembly_has_raw_sign_and_does_not_change_core_bookkeeping() {
        singular_assembly_preserves_bookkeeping(-2);
    }

    fn singular_assembly_preserves_bookkeeping(power: i32) {
        let mol = parse("1\n\nHe 0 0 0\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let base = local_terms(&Ctx::new(), &mol, &basis, &[]).unwrap();
        let shell = &basis.shells[0];
        for coefficient in [-0.4, 0.0, 1.0] {
            let model = LocalEcp::new(
                2,
                0,
                vec![GaussianTerm::new(power, 0.6, coefficient).unwrap()],
            )
            .unwrap();
            let ctx = Ctx::new().with_memory_limit(2 << 20);
            let got = local_terms(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &model,
                }],
            )
            .unwrap();
            let mut want = 0.0;
            for (i, &a) in shell.exponents.iter().enumerate() {
                for (j, &b) in shell.exponents.iter().enumerate() {
                    let prefactor = if power == -2 {
                        2.0 * std::f64::consts::PI.powf(1.5) / (a + b + 0.6).sqrt()
                    } else {
                        2.0 * std::f64::consts::PI / (a + b + 0.6)
                    };
                    want += coefficient * shell.coefficients[i] * shell.coefficients[j] * prefactor;
                }
            }
            assert!((got.attraction.get(0, 0) - base.attraction.get(0, 0) - want).abs() < 1e-13);
            assert_eq!(got.effective_charges, base.effective_charges);
            assert_eq!(got.removed_core_electrons, 0);
            assert_eq!((got.occupation.alpha, got.occupation.beta), (1, 1));
            assert_eq!(
                got.nuclear_repulsion.to_bits(),
                base.nuclear_repulsion.to_bits()
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn potential_exponent_and_coefficient_overflows_return_errors_without_leaking_memory() {
        let mol = parse("1\n\nHe 0 0 0\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        for power in [-2, -1, 0, 2] {
            for (exponent, coefficient) in [(f64::MAX, 1.0), (0.6, f64::MAX)] {
                // A single MAX-amplitude term can still have a finite integral;
                // sixteen terms force overflow even for the small r² overlap.
                let model = LocalEcp::new(
                    2,
                    0,
                    vec![GaussianTerm::new(power, exponent, coefficient).unwrap(); 16],
                )
                .unwrap();
                let ctx = Ctx::new().with_memory_limit(2 << 20);
                assert_eq!(
                    local_terms(
                        &ctx,
                        &mol,
                        &basis,
                        &[Site {
                            atom: 0,
                            potential: &model
                        }]
                    )
                    .unwrap_err()
                    .code(),
                    "INVALID_INPUT"
                );
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }

    /// The attraction assembly returns the refusal for a scalar nested one
    /// level above its ladders' certificates: the shell kernels beneath it
    /// can only panic.
    #[test]
    fn attraction_assembly_refuses_a_third_order_scalar_by_name() {
        use qemicore_tensor::dual::{Dual, HyperDual};
        type Third = Dual<HyperDual>;
        assert_eq!(
            <Third as Real>::ORDER,
            crate::boys::BOYS_CERTIFICATE.order() + 1
        );
        assert_eq!(
            <Third as Real>::ORDER,
            md::INVERSE_SQUARE_CERTIFICATE.order() + 1
        );
        let (mol, basis) = directional_fixture(false);
        let model = LocalEcp::new(11, 10, vec![GaussianTerm::new(-2, 0.6, 0.4).unwrap()]).unwrap();
        let assigned = [Some(&model), None];
        let ctx = Ctx::new();
        let third: Vec<[Third; 3]> = mol
            .atoms
            .iter()
            .map(|atom| {
                [atom.position.x, atom.position.y, atom.position.z].map(|x| Dual {
                    value: HyperDual::directions(x, 1.0, 1.0),
                    derivative: HyperDual::directions(1.0, 0.0, 0.0),
                })
            })
            .collect();
        let refused = attraction_at(&ctx, &basis, &assigned, &[1, 1], &third).unwrap_err();
        assert_eq!(refused.code(), "UNSUPPORTED");
        let text = refused.to_string();
        assert!(text.contains("derivative order 3"), "{text}");
        assert!(text.contains("through derivative order 2"), "{text}");
        // The certified depth is unaffected.
        let second: Vec<[HyperDual; 3]> = third.iter().map(|p| p.map(|x| x.value)).collect();
        assert!(attraction_at(&ctx, &basis, &assigned, &[1, 1], &second).is_ok());
    }
}
