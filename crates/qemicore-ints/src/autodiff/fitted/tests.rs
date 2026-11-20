use super::*;
use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_basis::Shell;
use qemicore_mol::io::{Format, parse};
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dual::HyperDual;

const WATER: &str = "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";
const JKFIT: &str = "def2-universal-JKFIT";
const RIFIT: &str = "cc-pVDZ-RIFIT";

fn system(xyz: &str, charge: i32, orbital: &str, fitting: &str) -> (Molecule, BasisSet, BasisSet) {
    let mol = parse(xyz, Format::Xyz, charge, 1).unwrap();
    let basis = BasisSet::build(orbital, &mol).unwrap();
    let auxiliary = BasisSet::build(fitting, &mol).unwrap();
    (mol, basis, auxiliary)
}

/// Symmetric, indefinite and not a density of anything: the contraction is an
/// identity in its weights, so the tests of it do not need a converged state.
fn weights(n: usize) -> (Matrix<f64>, Matrix<f64>) {
    let (mut p, mut w) = (Matrix::zeros(n, n), Matrix::zeros(n, n));
    for i in 0..n {
        for j in 0..n {
            let (lo, hi) = (i.min(j) as f64, i.max(j) as f64);
            p.set(i, j, 0.9 / (1.0 + hi - lo) - 0.07 * (lo + 0.5 * hi).sin());
            w.set(
                i,
                j,
                -0.4 / (1.0 + (hi - lo).powi(2)) + 0.05 * (hi - 2.0 * lo).cos(),
            );
        }
    }
    (p, w)
}

/// A general direction: no two atoms share a seed and none is along an axis.
fn direction(atoms: usize) -> Vec<[f64; 3]> {
    (0..atoms)
        .map(|a| {
            let a = a as f64;
            [0.3 - 0.25 * a, -0.2 + 0.31 * a, 0.5 - 0.17 * a * a]
        })
        .collect()
}

fn displaced(
    mol: &Molecule,
    sets: [&BasisSet; 2],
    seed: &[[f64; 3]],
    step: f64,
) -> (Molecule, [BasisSet; 2]) {
    let mut mol = mol.clone();
    for (atom, seed) in mol.atoms.iter_mut().zip(seed) {
        atom.position.x += step * seed[0];
        atom.position.y += step * seed[1];
        atom.position.z += step * seed[2];
    }
    let sets = sets.map(|set| {
        let mut set = set.clone();
        for shell in &mut set.shells {
            shell.center = mol.atoms[shell.atom].position;
        }
        set
    });
    (mol, sets)
}

/// The fitted Lagrangian value written from the SCF's own fitted tensor and
/// the engine's one-electron matrices: `B^P = M J^{-1/2}` from [`crate::df::fit`],
/// Coulomb as `Σ_P (B^P:P)²/2` and exchange as `−Σ_P tr(P B^P P B^P)/4`. No
/// fit coefficient, inverse metric or dual number enters.
fn reference_value(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    auxiliary: &BasisSet,
    p: &Matrix<f64>,
    w: &Matrix<f64>,
) -> f64 {
    let one = |operator| {
        MdEngine
            .one_electron(ctx, mol, basis, operator, Derivative::Value)
            .unwrap()
    };
    let (s, t, v) = (
        one(OneElectronOperator::Overlap),
        one(OneElectronOperator::Kinetic),
        one(OneElectronOperator::NuclearAttraction),
    );
    let n = basis.n_functions();
    let mut value = mol.nuclear_repulsion().unwrap();
    for i in 0..n {
        for j in 0..n {
            value += p.get(i, j) * (t.get(i, j) + v.get(i, j)) - w.get(i, j) * s.get(i, j);
        }
    }
    let fitted = crate::df::fit(ctx, basis, auxiliary).unwrap();
    assert_eq!(fitted.naux, fitted.naux_offered);
    for slab in fitted.b.chunks(n * n) {
        let mut charge = 0.0;
        let mut half = vec![0.0; n * n];
        for mu in 0..n {
            for nu in 0..n {
                charge += slab[mu * n + nu] * p.get(mu, nu);
                for la in 0..n {
                    half[mu * n + nu] += p.get(mu, la) * slab[la * n + nu];
                }
            }
        }
        let mut exchange = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                exchange += half[mu * n + nu] * half[nu * n + mu];
            }
        }
        value += 0.5 * charge * charge - 0.25 * exchange;
    }
    value
}

/// What a difference of one shell block may be off by beyond its measured
/// truncation, in ulps of the block's largest element over the step. The Boys
/// ladder is certified to `1e-14`, about 45 ulps, but a block of high angular
/// momentum is a cancelling sum of larger Hermite and solid-harmonic terms:
/// the most any of the 47,097 elements here needs is 3,900, in the pure l = 6
/// blocks, where the tangent and the extrapolated difference are 1.1e-10 of
/// the block's largest tangent apart.
const KERNEL_ULPS: f64 = 8192.0;

/// Rounding allowed to [`reference_value`], in ulps of the energy. It sums
/// `naux·nbf²` products of a tensor that has been through the inverse metric
/// root, and differs from the linear form's value by up to 90 ulps on the
/// fixtures here (8e-13 Ha at 27 Ha).
const ENERGY_ULPS: f64 = 1024.0;

/// The same for water in STO-3G, whose seven orbitals leave the two values
/// within 3 ulps of each other. The test that uses this checks that first.
const SMALL_ENERGY_ULPS: f64 = 64.0;

/// Central differences at three steps, extrapolated once, and what the finer
/// extrapolation can still be wrong by. Halving the step divides the `h⁴`
/// remainder by sixteen, so the change between the two extrapolations is
/// fifteen times what the finer one carries; the rounding of a difference is
/// `ulps` of the function's size over the step.
fn extrapolated(f: impl Fn(f64) -> Vec<f64>, step: f64, ulps: f64) -> Vec<(f64, f64)> {
    let difference = |h: f64| -> Vec<f64> {
        let (plus, minus) = (f(h), f(-h));
        plus.iter()
            .zip(&minus)
            .map(|(a, b)| (a - b) / (2.0 * h))
            .collect()
    };
    let (d1, d2, d4) = (
        difference(step),
        difference(2.0 * step),
        difference(4.0 * step),
    );
    let scale = f(0.0).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    (0..d1.len())
        .map(|k| {
            let (fine, coarse) = ((4.0 * d1[k] - d2[k]) / 3.0, (4.0 * d2[k] - d4[k]) / 3.0);
            (
                fine,
                (coarse - fine).abs() + ulps * f64::EPSILON * scale / step,
            )
        })
        .collect()
}

fn shell(
    l: u32,
    pure: bool,
    exponents: &[f64],
    coefficients: &[f64],
    at: Point,
    atom: usize,
) -> Shell {
    if pure {
        Shell::new_pure(l, exponents.to_vec(), coefficients, at, atom).unwrap()
    } else {
        Shell::new(l, exponents.to_vec(), coefficients, at, atom).unwrap()
    }
}

/// One dual block against extrapolated differences of the same `f64` block,
/// which is first tied bit for bit to `anchor`, the value block of the
/// four-centre route (the fit's own three-centre kernel is held to that route
/// by its tests). Shells that share one atom move together, so a `rigid` block
/// is constant and there is no difference to take: its tangent must vanish.
/// Returns the elements compared by difference and the loosest allowance,
/// relative to the block's largest tangent.
fn compare_block(
    name: &str,
    rigid: bool,
    dual: &[Dual],
    value: &dyn Fn(f64) -> Vec<f64>,
    anchor: &[f64],
) -> (usize, f64) {
    let here = value(0.0);
    assert_eq!(here.len(), anchor.len(), "{name}");
    let scale = here.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for k in 0..here.len() {
        assert_eq!(
            here[k].to_bits(),
            anchor[k].to_bits(),
            "{name}[{k}] value kernel"
        );
        assert_eq!(
            dual[k].value.to_bits(),
            here[k].to_bits(),
            "{name}[{k}] value channel"
        );
        if rigid {
            assert!(
                dual[k].derivative.abs() <= KERNEL_ULPS * f64::EPSILON * scale.max(1.0),
                "{name}[{k}]: a rigid block moved by {}",
                dual[k].derivative
            );
        }
    }
    if rigid {
        return (0, 0.0);
    }
    let differences = extrapolated(value, 2e-3, KERNEL_ULPS);
    // Relative to the block: a component that vanishes by symmetry has no
    // scale of its own.
    let largest = differences
        .iter()
        .fold(0.0_f64, |m, (fine, _)| m.max(fine.abs()));
    assert!(
        largest > 1e-6 * scale,
        "{name}: the block does not move: {largest:e} of {scale:e}"
    );
    let mut loosest = 0.0_f64;
    for (k, &(fine, allowed)) in differences.iter().enumerate() {
        assert!(
            allowed < 1e-7 * largest,
            "{name}[{k}]: the steps leave a vacuous test: {allowed:e} of {largest:e}"
        );
        assert!(
            (dual[k].derivative - fine).abs() <= allowed,
            "{name}[{k}]: {} != {fine} (allowed {allowed:e})",
            dual[k].derivative
        );
        loosest = loosest.max(allowed / largest);
    }
    (differences.len(), loosest)
}

/// The dual three- and two-centre blocks, over every angular momentum the
/// auxiliary admission lets through, against extrapolated central differences
/// of the `f64` blocks: contracted Cartesian and pure s/p/d orbital shells
/// against Cartesian and pure auxiliary shells from s to i.
#[test]
fn dual_three_and_two_centre_blocks_match_step_derived_differences_through_l_six() {
    let centres = [
        Point::bohr(0.1, -0.2, 0.3),
        Point::bohr(0.9, 0.7, -0.4),
        Point::bohr(-0.6, 0.8, 1.1),
    ];
    let seeds = [[0.3, -0.2, 0.5], [-0.4, 0.1, 0.2], [0.2, 0.6, -0.3]];
    let orbital = [
        shell(0, false, &[3.1, 0.7, 0.2], &[0.2, 0.5, 0.4], centres[0], 0),
        shell(1, false, &[1.9, 0.4], &[0.4, 0.7], centres[1], 1),
        shell(2, false, &[1.3, 0.5], &[0.6, 0.5], centres[0], 0),
        shell(1, true, &[0.8], &[1.0], centres[2], 2),
        shell(2, true, &[1.1, 0.3], &[0.3, 0.8], centres[1], 1),
    ];
    let mut auxiliary = Vec::new();
    for l in 0..=md::MAX_ANGULAR_MOMENTUM {
        auxiliary.push(shell(l, false, &[1.7, 0.6], &[0.4, 0.7], centres[2], 2));
        if l >= 2 {
            let atom = (l as usize) % 2;
            auxiliary.push(shell(l, true, &[0.9], &[1.0], centres[atom], atom));
        }
    }
    let at = |s: &Shell, step: f64| -> [f64; 3] {
        let (p, seed) = (centres[s.atom], seeds[s.atom]);
        [
            p.x + step * seed[0],
            p.y + step * seed[1],
            p.z + step * seed[2],
        ]
    };
    let seeded = |s: &Shell| -> [Dual; 3] {
        let (p, seed) = (at(s, 0.0), seeds[s.atom]);
        [0, 1, 2].map(|d| Dual {
            value: p[d],
            derivative: seed[d],
        })
    };
    let (mut checked, mut loosest) = (0_usize, 0.0_f64);
    let mut tally = |(count, allowance): (usize, f64)| {
        checked += count;
        loosest = loosest.max(allowance);
    };
    for (i, si) in orbital.iter().enumerate() {
        for (j, sj) in orbital.iter().enumerate() {
            for (k, sp) in auxiliary.iter().enumerate() {
                tally(compare_block(
                    &format!("({i} {j}|{k})"),
                    si.atom == sj.atom && sj.atom == sp.atom,
                    &md::three_centre_at([si, sj, sp], [seeded(si), seeded(sj), seeded(sp)]),
                    &|h| md::three_centre_at([si, sj, sp], [at(si, h), at(sj, h), at(sp, h)]),
                    &md::three_centre_block(si, sj, sp),
                ));
            }
        }
    }
    for (k, sp) in auxiliary.iter().enumerate() {
        for (l, sq) in auxiliary.iter().enumerate() {
            tally(compare_block(
                &format!("({k}|{l})"),
                sp.atom == sq.atom,
                &md::two_centre_at([sp, sq], [seeded(sp), seeded(sq)]),
                &|h| md::two_centre_at([sp, sq], [at(sp, h), at(sq, h)]),
                &md::two_centre_block(sp, sq),
            ));
        }
    }
    assert_eq!(checked, 47_097);
    assert!(loosest < 2e-8, "{loosest:e}");
}

/// The stationary linear form against the fitted energy it claims to be the
/// derivative of. The value is the SCF's own fitted tensor contracted by brute
/// force, and the derivative is its extrapolated central difference: contracted
/// Cartesian and pure s/p/d orbital shells, auxiliary shells through g, and
/// weights that are not stationary, since nothing here needs them to be.
#[test]
fn the_linear_form_is_the_fitted_energy_and_its_step_derived_derivative() {
    let ctx = Ctx::new();
    // Cartesian d, pure d, and a g auxiliary shell: each is somewhere below.
    let mut shapes = [false; 3];
    for (xyz, charge, orbital, fitting) in [
        (WATER, 0, "STO-3G", JKFIT),
        (WATER, 0, "cc-pVDZ", RIFIT),
        (WATER, 0, "6-31G*", RIFIT),
        ("2\n\nHe 0 0 0\nH 0.1 0.2 0.85\n", 1, "6-31G", JKFIT),
    ] {
        let (mol, basis, auxiliary) = system(xyz, charge, orbital, fitting);
        let d = |set: &BasisSet, pure: bool| set.shells.iter().any(|s| s.l == 2 && s.pure == pure);
        shapes[0] |= d(&basis, false) && basis.shells.iter().any(|s| s.exponents.len() > 1);
        shapes[1] |= d(&basis, true);
        shapes[2] |= auxiliary.shells.iter().any(|s| s.l == 4);
        let (p, w) = weights(basis.n_functions());
        let seed = direction(mol.len());
        let got = rhf_lagrangian(&ctx, &mol, &basis, &auxiliary, &p, &w, &seed).unwrap();
        let energy = |step: f64| {
            let (mol, [basis, auxiliary]) = displaced(&mol, [&basis, &auxiliary], &seed, step);
            vec![reference_value(&ctx, &mol, &basis, &auxiliary, &p, &w)]
        };
        let here = energy(0.0)[0];
        assert!(
            (got.value - here).abs() < 1e-11 * here.abs().max(1.0),
            "{orbital}/{fitting}: {} != {here}",
            got.value
        );
        let (fine, allowed) = extrapolated(energy, 2e-3, ENERGY_ULPS)[0];
        assert!(
            allowed < 1e-8,
            "{orbital}/{fitting}: the steps leave a vacuous test: {allowed:e}"
        );
        assert!(
            (got.derivative - fine).abs() <= allowed,
            "{orbital}/{fitting}: {} != {fine} (allowed {allowed:e})",
            got.derivative
        );
        assert!(got.derivative.abs() > 1e-2);
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(shapes, [true; 3]);
}

/// Where the auxiliary set spans every orbital product the fit is exact, and
/// the fitted contraction must return the dense one: the existing unscreened
/// four-centre Lagrangian, which shares no fit, metric or coefficient with it.
///
/// Two atoms carry one s and one p primitive of a common exponent `α`. Every
/// product of two of them is a polynomial of degree at most two times a
/// Gaussian of exponent `2α`, on one of the atoms or at their midpoint. A
/// third atom sits at the midpoint with no orbital functions, and all three
/// carry Cartesian s, p and d auxiliary primitives of exponent `2α`. The fit's
/// error is quadratic in its residual, which vanishes here, so the first
/// derivative agrees in every direction, the midpoint atom moving off the
/// midpoint included.
#[test]
fn a_complete_auxiliary_set_reproduces_the_dense_contraction() {
    let ctx = Ctx::new();
    let (a, b) = ([0.15, -0.3, 0.2], [0.75, 0.9, 2.3]);
    let middle = [0, 1, 2].map(|d| 0.5 * (a[d] + b[d]));
    let point = |p: [f64; 3]| Point::bohr(p[0], p[1], p[2]);
    let mol = Molecule::new(
        vec![
            Atom::new("H", point(a)).unwrap(),
            Atom::new("He", point(middle)).unwrap(),
            Atom::new("H", point(b)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let alpha = 0.55;
    let mut orbital = Vec::new();
    for atom in [0, 2] {
        for l in [0, 1] {
            let at = mol.atoms[atom].position;
            orbital.push(shell(l, false, &[alpha], &[1.0], at, atom));
        }
    }
    let mut fitting = Vec::new();
    for atom in 0..3 {
        for l in 0..=2 {
            let at = mol.atoms[atom].position;
            fitting.push(shell(l, false, &[2.0 * alpha], &[1.0], at, atom));
        }
    }
    let basis = BasisSet {
        name: "one exponent".into(),
        shells: orbital,
    };
    let auxiliary = BasisSet {
        name: "its products".into(),
        shells: fitting,
    };
    let (p, w) = weights(basis.n_functions());
    let contraction = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap();
    assert_eq!(contraction.auxiliary_functions(), 30);
    let mut largest = 0.0_f64;
    for seed in [
        direction(3),
        vec![[0.0; 3], [0.4, -0.7, 0.2], [0.0; 3]],
        vec![[0.5, 0.1, -0.3], [0.0; 3], [0.0; 3]],
        vec![[0.0; 3], [0.0; 3], [-0.2, 0.6, 0.9]],
    ] {
        let got = contraction.lagrangian(&ctx, &seed).unwrap();
        let want = super::super::rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &seed).unwrap();
        assert!(
            (got.value - want.value).abs() < 1e-10,
            "{} != {}",
            got.value,
            want.value
        );
        assert!(
            (got.derivative - want.derivative).abs() < 1e-9,
            "{} != {}",
            got.derivative,
            want.derivative
        );
        largest = largest.max(want.derivative.abs());
    }
    assert!(largest > 0.1, "the tangents are too small to test against");

    // One auxiliary shell short of complete, the two are different numbers:
    // the agreement above is the fit being exact, not the test being loose.
    let mut short = auxiliary.clone();
    short.shells.remove(5);
    let seed = direction(3);
    let got = rhf_lagrangian(&ctx, &mol, &basis, &short, &p, &w, &seed).unwrap();
    let want = super::super::rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &seed).unwrap();
    assert!((got.value - want.value).abs() > 1e-6);
    assert!((got.derivative - want.derivative).abs() > 1e-6);
}

/// The fitted two-electron energy `Σ_PQ [J⁻¹]_PQ (g_P g_Q/2 − (P M^P P):M^Q/4)`
/// in dual arithmetic, through a dual Cholesky solve of the dual metric: the
/// response of the fit is differentiated instead of argued away.
fn solved(
    basis: &BasisSet,
    auxiliary: &BasisSet,
    p: &Matrix<f64>,
    positions: &[[Dual; 3]],
) -> Dual {
    let (n, m) = (basis.n_functions(), auxiliary.n_functions());
    let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
    let zero = Dual::from_f64(0.0);
    let mut metric = vec![zero; m * m];
    for (k, sp) in auxiliary.shells.iter().enumerate() {
        for (l, sq) in auxiliary.shells.iter().enumerate() {
            let block = md::two_centre_at([sp, sq], [positions[sp.atom], positions[sq.atom]]);
            for x in 0..sp.size() {
                for y in 0..sq.size() {
                    metric[(aux_offsets[k] + x) * m + aux_offsets[l] + y] =
                        block[x * sq.size() + y];
                }
            }
        }
    }
    // Rows: orbital pair. Columns: auxiliary function.
    let mut three = vec![zero; n * n * m];
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            for (k, sp) in auxiliary.shells.iter().enumerate() {
                let block = md::three_centre_at(
                    [si, sj, sp],
                    [positions[si.atom], positions[sj.atom], positions[sp.atom]],
                );
                for a in 0..si.size() {
                    for b in 0..sj.size() {
                        let pair = (offsets[i] + a) * n + offsets[j] + b;
                        for x in 0..sp.size() {
                            three[pair * m + aux_offsets[k] + x] =
                                block[(a * sj.size() + b) * sp.size() + x];
                        }
                    }
                }
            }
        }
    }
    // J = L Lᵀ, then `L⁻¹ v` by forward substitution.
    let mut lower = vec![zero; m * m];
    for r in 0..m {
        for c in 0..=r {
            let mut acc = metric[r * m + c];
            for k in 0..c {
                acc -= lower[r * m + k] * lower[c * m + k];
            }
            lower[r * m + c] = if r == c {
                acc.sqrt()
            } else {
                acc / lower[c * m + c]
            };
        }
    }
    let forward = |v: &[Dual]| -> Vec<Dual> {
        let mut y = vec![zero; m];
        for r in 0..m {
            let mut acc = v[r];
            for k in 0..r {
                acc -= lower[r * m + k] * y[k];
            }
            y[r] = acc / lower[r * m + r];
        }
        y
    };
    let weight = |mu: usize, nu: usize| Dual::from_f64(p.get(mu, nu));
    let mut charge = vec![zero; m];
    for mu in 0..n {
        for nu in 0..n {
            for x in 0..m {
                charge[x] += weight(mu, nu) * three[(mu * n + nu) * m + x];
            }
        }
    }
    let mut energy = zero;
    for x in forward(&charge) {
        energy += Dual::from_f64(0.5) * x * x;
    }
    // (P M^P P)_λσ for every auxiliary function, then one solve per pair.
    for la in 0..n {
        for sig in 0..n {
            let mut dressed = vec![zero; m];
            for mu in 0..n {
                for nu in 0..n {
                    let both = weight(la, mu) * weight(nu, sig);
                    for x in 0..m {
                        dressed[x] += both * three[(mu * n + nu) * m + x];
                    }
                }
            }
            let left = forward(&dressed);
            let right = forward(&three[(la * n + sig) * m..][..m]);
            for x in 0..m {
                energy -= Dual::from_f64(0.25) * left[x] * right[x];
            }
        }
    }
    energy
}

/// The same derivative reached without the stationarity argument, by
/// [`solved`]. The one-electron, nuclear and overlap terms come from the dense
/// traversal with a zero two-particle weight.
#[test]
fn differentiating_through_the_metric_solve_gives_the_same_tangent() {
    let ctx = Ctx::new();
    for (xyz, charge, orbital, fitting) in [
        ("2\n\nHe 0 0 0\nH 0.1 0.2 0.85\n", 1, "6-31G", JKFIT),
        (WATER, 0, "STO-3G", RIFIT),
    ] {
        let (mol, basis, auxiliary) = system(xyz, charge, orbital, fitting);
        let (p, w) = weights(basis.n_functions());
        let seed = direction(mol.len());
        let positions: Vec<[Dual; 3]> = mol
            .atoms
            .iter()
            .zip(&seed)
            .map(|(atom, seed)| {
                let x = [atom.position.x, atom.position.y, atom.position.z];
                [0, 1, 2].map(|d| Dual {
                    value: x[d],
                    derivative: seed[d],
                })
            })
            .collect();
        let rest =
            super::super::evaluate_contracted(&ctx, &mol, &basis, &p, &w, &positions, None, |_| {
                0.0
            })
            .unwrap();
        let want = rest + solved(&basis, &auxiliary, &p, &positions);
        let got = rhf_lagrangian(&ctx, &mol, &basis, &auxiliary, &p, &w, &seed).unwrap();
        assert!(
            (got.value - want.value).abs() < 1e-11 * want.value.abs().max(1.0),
            "{orbital}: {} != {}",
            got.value,
            want.value
        );
        assert!(
            (got.derivative - want.derivative).abs() < 1e-10,
            "{orbital}: {} != {}",
            got.derivative,
            want.derivative
        );
        assert!(want.derivative.abs() > 1e-2);
    }
}

/// Rigid motions. A uniform translation leaves the fitted Lagrangian unchanged
/// for any weights. A rigid rotation does so for any weights over an s-only
/// orbital basis, although the p and d auxiliary coefficients are held fixed
/// while their functions turn: that is the stationarity of the fit, measured.
/// The tangent is linear in the seed, and the value does not depend on it.
#[test]
fn rigid_motions_and_seed_linearity_hold_with_fixed_fit_coefficients() {
    let ctx = Ctx::new();
    let (mol, basis, auxiliary) = system(WATER, 0, "STO-3G", JKFIT);
    let (p, w) = weights(basis.n_functions());
    let contraction = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap();
    let seed = direction(3);
    let here = contraction.lagrangian(&ctx, &seed).unwrap();
    assert!(here.derivative.abs() > 0.1);
    let uniform = contraction
        .lagrangian(&ctx, &[[0.7, -0.4, 0.9]; 3])
        .unwrap();
    assert!(uniform.derivative.abs() < 1e-10, "{}", uniform.derivative);
    assert_eq!(uniform.value.to_bits(), here.value.to_bits());
    let doubled: Vec<_> = seed.iter().map(|s| s.map(|x| 2.0 * x)).collect();
    let twice = contraction.lagrangian(&ctx, &doubled).unwrap();
    assert!((twice.derivative - 2.0 * here.derivative).abs() < 1e-11);
    let plain: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    assert_eq!(
        contraction.evaluate(&ctx, &plain).unwrap().to_bits(),
        here.value.to_bits()
    );

    let (mol, basis, auxiliary) = system(
        "3\n\nHe 0 0 0\nH 0.1 0.2 0.85\nH 0.9 -0.3 0.2\n",
        2,
        "6-31G",
        JKFIT,
    );
    assert!(basis.shells.iter().all(|s| s.l == 0));
    assert!(auxiliary.shells.iter().any(|s| s.l == 2));
    let (p, w) = weights(basis.n_functions());
    let contraction = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap();
    let general = contraction.lagrangian(&ctx, &direction(3)).unwrap();
    assert!(general.derivative.abs() > 1e-2);
    for axis in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, -0.5, 0.8]] {
        let turn: Vec<[f64; 3]> = mol
            .atoms
            .iter()
            .map(|a| {
                let r = [a.position.x, a.position.y, a.position.z];
                [
                    axis[1] * r[2] - axis[2] * r[1],
                    axis[2] * r[0] - axis[0] * r[2],
                    axis[0] * r[1] - axis[1] * r[0],
                ]
            })
            .collect();
        let torque = contraction.lagrangian(&ctx, &turn).unwrap().derivative;
        assert!(torque.abs() < 1e-10, "{torque}");
    }
}

/// Water with every auxiliary shell of one hydrogen repeated at a scaled
/// exponent: the closer the copy, the lower the metric's lowest eigenvalue.
fn crowded(scale: f64) -> (Molecule, BasisSet, BasisSet) {
    let (mol, basis, mut auxiliary) = system(WATER, 0, "STO-3G", JKFIT);
    let copies: Vec<_> = auxiliary
        .shells
        .iter()
        .filter(|s| s.atom == 1)
        .cloned()
        .collect();
    for mut copy in copies {
        for exponent in &mut copy.exponents {
            *exponent *= scale;
        }
        auxiliary.shells.push(copy);
    }
    (mol, basis, auxiliary)
}

/// The conditioning floor sits where the tangent was measured. Just above it
/// the tangent still matches extrapolated differences of the fitted energy at
/// 5e-9; below it, and below the fit's own threshold, the contraction refuses
/// and says which.
#[test]
fn the_metric_floor_admits_what_was_measured_and_refuses_below_it() {
    let ctx = Ctx::new();
    let (mol, basis, auxiliary) = crowded(1.03);
    let (p, w) = weights(basis.n_functions());
    let seed = direction(3);
    let contraction = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap();
    let floor = contraction.metric_floor();
    assert!(
        (MIN_METRIC_EIGENVALUE..3.0 * MIN_METRIC_EIGENVALUE).contains(&floor),
        "{floor:e}"
    );
    // Asked before any weights exist, the figure is the same one.
    assert_eq!(
        metric_floor(&ctx, &mol, &auxiliary).unwrap().to_bits(),
        floor.to_bits()
    );
    let got = contraction.lagrangian(&ctx, &seed).unwrap();
    let energy = |step: f64| {
        let (mol, [basis, auxiliary]) = displaced(&mol, [&basis, &auxiliary], &seed, step);
        vec![reference_value(&ctx, &mol, &basis, &auxiliary, &p, &w)]
    };
    // The two values agree to a few ulps even at this metric, so the
    // differences resolve well below what is measured.
    let here = energy(0.0)[0];
    assert!((got.value - here).abs() <= SMALL_ENERGY_ULPS * f64::EPSILON * here.abs());
    let (fine, allowed) = extrapolated(energy, 2e-3, SMALL_ENERGY_ULPS)[0];
    assert!(
        allowed < 1e-9,
        "the steps leave a vacuous test: {allowed:e}"
    );
    // Not `allowed`: the rounding of the coefficients is what is measured
    // here, and at this metric it is larger than the differences' own.
    assert!(
        (got.derivative - fine).abs() < 5e-9,
        "{} != {fine}",
        got.derivative
    );
    drop(contraction);

    // The unmodified set is an order above the floor.
    let (_, _, plain) = system(WATER, 0, "STO-3G", JKFIT);
    let ordinary = Contraction::new(&ctx, &mol, &basis, &plain, &p, &w).unwrap();
    assert!(ordinary.metric_floor() > 10.0 * MIN_METRIC_EIGENVALUE);
    drop(ordinary);

    let (mol, basis, auxiliary) = crowded(1.01);
    let refused = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(text.contains("lowest eigenvalue"), "{text}");
    assert!(text.contains("at least 1e-8"), "{text}");
    // One rule, so one refusal, with or without weights.
    let early = metric_floor(&ctx, &mol, &auxiliary).unwrap_err();
    assert_eq!(early.to_string(), text);
    // The energy fit itself keeps every direction of that set.
    let fitted = crate::df::fit(&ctx, &basis, &auxiliary).unwrap();
    assert_eq!(fitted.naux, fitted.naux_offered);

    for scale in [1.001, 1.0] {
        let (mol, basis, auxiliary) = crowded(scale);
        let fitted = crate::df::fit(&ctx, &basis, &auxiliary).unwrap();
        assert!(fitted.naux < fitted.naux_offered);
        let refused = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap_err();
        assert_eq!(refused.code(), "UNSUPPORTED");
        let text = refused.to_string();
        assert!(text.contains("rank-truncated auxiliary metric"), "{text}");
        let kept = format!("{} of {} directions kept", fitted.naux, fitted.naux_offered);
        assert!(text.contains(&kept), "{text}");
        let early = metric_floor(&ctx, &mol, &auxiliary).unwrap_err();
        assert_eq!(early.to_string(), text);
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Where `def2-universal-JKFIT` sits against the floor, which no argument
/// supplies: eight first-row molecules near their equilibrium geometries,
/// measured from 5.4e-8 (acetylene) to 1.7e-7 (hydrogen fluoride). The metric
/// belongs to the geometry and the auxiliary set alone, so no orbital basis
/// enters. The margin over a refusal is a factor of five at the low end, not
/// orders, and the band says so.
#[test]
fn the_default_auxiliary_set_clears_the_floor_on_eight_first_row_molecules() {
    let ctx = Ctx::new();
    for (name, xyz) in [
        ("N2", "2\n\nN 0 0 0\nN 0 0 1.098\n"),
        ("CO", "2\n\nC 0 0 0\nO 0 0 1.128\n"),
        ("HF", "2\n\nH 0 0 0\nF 0 0 0.917\n"),
        (
            "C2H2",
            "4\n\nC 0 0 0.6015\nC 0 0 -0.6015\nH 0 0 1.6645\nH 0 0 -1.6645\n",
        ),
        (
            "CH4",
            "5\n\nC 0 0 0\nH 0.6287 0.6287 0.6287\nH -0.6287 -0.6287 0.6287\n\
             H -0.6287 0.6287 -0.6287\nH 0.6287 -0.6287 -0.6287\n",
        ),
        (
            "NH3",
            "4\n\nN 0 0 0.1173\nH 0 0.9377 -0.2737\nH 0.8121 -0.4689 -0.2737\n\
             H -0.8121 -0.4689 -0.2737\n",
        ),
        ("H2O", WATER),
        (
            "H2O2",
            "4\n\nO 0 0.7375 -0.0528\nO 0 -0.7375 -0.0528\nH 0.8190 0.8170 0.4220\n\
             H -0.8190 -0.8170 0.4220\n",
        ),
    ] {
        let mol = parse(xyz, Format::Xyz, 0, 1).unwrap();
        let auxiliary = BasisSet::build(JKFIT, &mol).unwrap();
        let floor = metric_floor(&ctx, &mol, &auxiliary).unwrap();
        assert!((4e-8..3e-7).contains(&floor), "{name}: {floor:e}");
        assert!(floor > 4.0 * MIN_METRIC_EIGENVALUE, "{name}: {floor:e}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn inputs_outside_the_proof_domain_are_refused_by_name() {
    let ctx = Ctx::new();
    let (mol, basis, auxiliary) = system("2\n\nHe 0 0 0\nH 0.1 0.2 0.85\n", 1, "6-31G", JKFIT);
    let (p, w) = weights(basis.n_functions());
    let seed = direction(2);
    let run = |basis: &BasisSet, auxiliary: &BasisSet, p: &Matrix<f64>, seed: &[[f64; 3]]| {
        let refused = rhf_lagrangian(&ctx, &mol, basis, auxiliary, p, &w, seed).unwrap_err();
        assert_eq!(ctx.memory().used(), 0);
        refused
    };
    let field = |error: &QError| match error {
        QError::InvalidInput { field, .. } => field.clone(),
        other => panic!("{other}"),
    };

    // The auxiliary set, each limit on its own.
    let mut high = auxiliary.clone();
    high.shells[0].l = md::MAX_ANGULAR_MOMENTUM + 1;
    let refused = run(&basis, &high, &p, &seed);
    assert_eq!(refused.code(), "UNSUPPORTED");
    assert!(
        refused.to_string().contains("l = 7 in the auxiliary basis"),
        "{refused}"
    );

    let mut large = auxiliary.clone();
    while large.n_functions() <= MAX_AUXILIARY_FUNCTIONS {
        large.shells.extend(auxiliary.shells.iter().cloned());
    }
    let refused = run(&basis, &large, &p, &seed);
    assert_eq!(field(&refused), "autodiff.fitted.auxiliary");
    assert!(
        refused
            .to_string()
            .contains("limited to 512 auxiliary functions"),
        "{refused}"
    );

    let mut cases: Vec<BasisSet> = Vec::new();
    let mut empty = auxiliary.clone();
    empty.shells.clear();
    cases.push(empty);
    let mut long = auxiliary.clone();
    long.shells[0].exponents = (1..=13).map(f64::from).collect();
    long.shells[0].coefficients = vec![0.1; 13];
    cases.push(long);
    let mut ragged = auxiliary.clone();
    ragged.shells[0].coefficients.push(0.1);
    cases.push(ragged);
    let mut adrift = auxiliary.clone();
    adrift.shells[0].center.x += 1.0;
    cases.push(adrift);
    let mut orphan = auxiliary.clone();
    orphan.shells[0].atom = 2;
    cases.push(orphan);
    for exponent in [f64::NAN, -1.0, 1e300, 1e-300] {
        let mut bad = auxiliary.clone();
        bad.shells[0].exponents[0] = exponent;
        cases.push(bad);
    }
    for bad in &cases {
        assert_eq!(
            field(&run(&basis, bad, &p, &seed)),
            "autodiff.fitted.auxiliary"
        );
    }

    // The orbital domain is the dense proof's, unchanged.
    let mut bad = basis.clone();
    bad.shells[0].l = 3;
    assert_eq!(
        field(&run(&bad, &auxiliary, &p, &seed)),
        "autodiff.reference"
    );
    let mut skew = p.clone();
    skew.set(0, 1, skew.get(0, 1) + 1e-6);
    assert_eq!(
        field(&run(&basis, &auxiliary, &skew, &seed)),
        "autodiff.reference"
    );
    assert_eq!(
        field(&run(&basis, &auxiliary, &Matrix::zeros(3, 3), &seed)),
        "autodiff.reference"
    );
    assert_eq!(
        field(&run(&basis, &auxiliary, &p, &seed[..1])),
        "autodiff.reference"
    );
    let infinite = [[0.0; 3], [0.0, f64::INFINITY, 0.0]];
    assert_eq!(
        field(&run(&basis, &auxiliary, &p, &infinite)),
        "autodiff.reference"
    );
}

/// A scalar nested one level above the Boys certificate is refused by the
/// contraction, by name, before any integral is formed.
#[test]
fn the_pass_refuses_a_third_order_scalar_by_name() {
    type Third = Dual<HyperDual>;
    assert_eq!(
        <Third as Real>::ORDER,
        crate::boys::BOYS_CERTIFICATE.order() + 1
    );
    let ctx = Ctx::new();
    let (mol, basis, auxiliary) = system("2\n\nHe 0 0 0\nH 0.1 0.2 0.85\n", 1, "6-31G", JKFIT);
    let (p, w) = weights(basis.n_functions());
    let contraction = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap();
    let positions: Vec<[Third; 3]> = mol
        .atoms
        .iter()
        .map(|atom| {
            [atom.position.x, atom.position.y, atom.position.z].map(|x| Dual {
                value: HyperDual::directions(x, 1., 1.),
                derivative: HyperDual::directions(1., 0., 0.),
            })
        })
        .collect();
    let refused = contraction.evaluate(&ctx, &positions).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(
        text.contains("qemicore_ints::boys::boys_ladder_real_into"),
        "{text}"
    );
    assert!(text.contains("through derivative order 2"), "{text}");
}

fn sixteen_helium() -> (Molecule, BasisSet, BasisSet) {
    use std::fmt::Write as _;
    let mut xyz = String::from("16\n\n");
    for i in 0..16 {
        let (x, y, z) = (i / 4, (i / 2) % 2, i % 2);
        writeln!(xyz, "He {} {} {}", 2 * x, 2 * y, 2 * z).unwrap();
    }
    system(&xyz, 0, "6-31G", JKFIT)
}

/// The quotes at the admitted ceiling, and the largest orbital layout
/// admitted at exactly what is quoted for it and refused one byte short:
/// sixteen helium atoms, 32 shells and AOs against 368 auxiliary functions.
/// This ties the reservations to the quotes; it does not instrument what the
/// allocator hands out.
#[test]
fn the_32_ao_layout_is_admitted_at_exactly_its_quoted_reservations() {
    assert_eq!(retained_bytes(32, MAX_AUXILIARY_FUNCTIONS), 6 << 20);
    assert_eq!(preparation_bytes(32, MAX_AUXILIARY_FUNCTIONS), 21_004_288);

    let (mol, basis, auxiliary) = sixteen_helium();
    let (nbf, naux) = (basis.n_functions(), auxiliary.n_functions());
    assert_eq!((nbf, basis.shells.len(), naux), (32, 32, 368));
    let (p, w) = weights(nbf);
    let (retained, preparation) = (retained_bytes(nbf, naux), preparation_bytes(nbf, naux));
    assert_eq!((retained, preparation), (4_098_048, 12_562_432));
    // Below the accounting threshold at first order for this pairing.
    assert!(pass_bytes(&basis, &auxiliary, <Dual as Scalar>::SIZE) < 1 << 20);

    let short = Ctx::new().with_memory_limit(retained + preparation - 1);
    let refused = Contraction::new(&short, &mol, &basis, &auxiliary, &p, &w).unwrap_err();
    assert_eq!(refused.code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);

    let exact = Ctx::new().with_memory_limit(retained + preparation);
    let contraction = Contraction::new(&exact, &mol, &basis, &auxiliary, &p, &w).unwrap();
    assert_eq!(exact.memory().used(), retained);
    let mut seed = vec![[0.0; 3]; 16];
    seed[5] = [0.3, -0.2, 0.5];
    let got = contraction.lagrangian(&exact, &seed).unwrap();
    assert_eq!(exact.memory().used(), retained);
    // Moving the other fifteen atoms the opposite way is the same change of
    // every internal coordinate, reached through different integrals.
    let mut others = vec![[-0.3, 0.2, -0.5]; 16];
    others[5] = [0.0; 3];
    let mirrored = contraction.lagrangian(&exact, &others).unwrap();
    assert!(got.derivative.abs() > 1e-3);
    assert!((got.derivative - mirrored.derivative).abs() < 1e-9);
    drop(contraction);
    assert_eq!(exact.memory().used(), 0);

    // The metric alone, asked before a reference exists.
    let alone = metric_bytes(naux);
    assert_eq!(alone, 4_333_568);
    assert!(alone < preparation);
    let short = Ctx::new().with_memory_limit(alone - 1);
    assert_eq!(
        metric_floor(&short, &mol, &auxiliary).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    let exact = Ctx::new().with_memory_limit(alone);
    let floor = metric_floor(&exact, &mol, &auxiliary).unwrap();
    assert!(floor > MIN_METRIC_EIGENVALUE);
    assert_eq!((short.memory().used(), exact.memory().used()), (0, 0));
}

/// Non-zero Hermite coefficients of `xⁱ e^{−a x²}` about its own centre,
/// from the raising relation `Eⁱ⁺¹_t = Eⁱ_{t−1}/2a + (t+1) Eⁱ_{t+1}` written
/// out here: the factors a lone shell contributes per Cartesian direction.
fn hermite_terms(power: usize, a: f64) -> usize {
    let mut e = vec![0.0; power + 2];
    e[0] = 1.0;
    for i in 0..power {
        let mut next = vec![0.0; power + 2];
        for t in 0..=i + 1 {
            let lower = if t == 0 { 0.0 } else { e[t - 1] };
            next[t] = lower / (2.0 * a) + (t as f64 + 1.0) * e[t + 1];
        }
        e = next;
    }
    e.iter().filter(|x| **x != 0.0).count()
}

/// The factor lists are priced per component, and the price has to cover the
/// component with the most factors, which is not the one with the highest
/// single power. Counted here from the expansion itself for every component
/// through l = 6, with a list growing by doubling from four slots.
#[test]
fn the_factor_quote_covers_every_component_through_l_six() {
    // x² alone has two, at t = 0 and 2: the case a bound of `(l/3 + 1)³`
    // prices at one.
    assert_eq!(hermite_terms(2, 0.7), 2);
    let mut most = Vec::new();
    for l in 0..=md::MAX_ANGULAR_MOMENTUM {
        let mut largest = 0;
        for (i, j, k) in qemicore_basis::ordering::cartesian_components(l) {
            let count = [i, j, k]
                .iter()
                .fold(1, |n, &power| n * hermite_terms(power as usize, 0.7));
            let held = count.next_power_of_two().max(4) as u64;
            assert!(
                held <= factor_slots(u64::from(l)),
                "l = {l}, ({i}, {j}, {k}): {held} slots"
            );
            largest = largest.max(count);
        }
        most.push(largest);
    }
    assert_eq!(most, [1, 1, 2, 2, 4, 4, 8]);
}

/// The pass quote is a function of the two sets' shapes and of the scalar's
/// width, and reaches the accounting threshold only at the very top of the
/// admitted domain.
#[test]
fn the_pass_quote_follows_the_shapes_and_the_scalar_width() {
    let at = Point::bohr(0.0, 0.0, 0.0);
    let twelve: Vec<f64> = (1..=12).map(f64::from).collect();
    let set = |l: u32| BasisSet {
        name: "top".into(),
        shells: vec![shell(l, false, &twelve, &[0.1; 12], at, 0)],
    };
    let (dual, hyper) = (<Dual as Scalar>::SIZE, <HyperDual as Scalar>::SIZE);
    assert_eq!((dual, hyper), (16, 32));
    let top = md::MAX_ANGULAR_MOMENTUM;
    // By hand for d against i with twelve primitives in both. Elements: a
    // 13⁴ table and its ladder of 13, four blocks of 6·6·28, three
    // one-electron blocks of 36, a ket intermediate of 28·7³, and expansion
    // tables of 3·(144·9·6 + 2·12·7·8); 69,678 in all. Factor slots: 28
    // lists of 64, each slot a scalar and three indices.
    assert_eq!(28_561 + 13 + 4 * 1_008 + 108 + 9_604 + 27_360, 69_678);
    assert_eq!(
        pass_bytes(&set(2), &set(top), dual),
        16 * 69_678 + 1_792 * 40
    );
    assert_eq!(
        pass_bytes(&set(2), &set(top), hyper),
        32 * 69_678 + 1_792 * 56
    );
    assert_eq!(pass_bytes(&set(2), &set(top), dual), 1_186_528);
    // With twelve primitives everywhere no other pairing of angular momenta
    // reaches the accounting threshold at first order, and that one does not
    // with a single primitive.
    for la in 0..=2 {
        for lx in 0..=top {
            assert_eq!(
                pass_bytes(&set(la), &set(lx), dual) >= 1 << 20,
                (la, lx) == (2, top),
                "({la}, {lx})"
            );
        }
    }
    let one = |l: u32| BasisSet {
        name: "short".into(),
        shells: vec![shell(l, false, &[1.0], &[1.0], at, 0)],
    };
    assert!(pass_bytes(&one(2), &one(top), dual) < 1 << 20);
    assert!(pass_bytes(&set(2), &set(4), dual) < 1 << 20);
    assert!(pass_bytes(&set(0), &set(0), dual) < pass_bytes(&set(1), &set(0), dual));
    assert!(pass_bytes(&set(2), &set(4), dual) < pass_bytes(&set(2), &set(4), hyper));
}

#[test]
fn cancellation_is_reported_from_preparation_and_from_the_pass() {
    let (mol, basis, auxiliary) = system(WATER, 0, "STO-3G", RIFIT);
    let (p, w) = weights(basis.n_functions());
    let seed = direction(3);
    let ctx = Ctx::new();
    let contraction = Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w).unwrap();
    ctx.cancel_token().cancel();
    assert_eq!(
        contraction.lagrangian(&ctx, &seed).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        Contraction::new(&ctx, &mol, &basis, &auxiliary, &p, &w)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    drop(contraction);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn value_and_tangent_bits_do_not_depend_on_the_worker_count() {
    let (mol, basis, auxiliary) = system(WATER, 0, "cc-pVDZ", RIFIT);
    let (p, w) = weights(basis.n_functions());
    let seed = direction(3);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let got =
                    rhf_lagrangian(&Ctx::new(), &mol, &basis, &auxiliary, &p, &w, &seed).unwrap();
                (got.value.to_bits(), got.derivative.to_bits())
            })
    };
    let single = run(1);
    for threads in [2, 8] {
        assert_eq!(run(threads), single);
    }
}
