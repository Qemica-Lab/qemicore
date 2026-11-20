//! The lattice kernels against the molecular engine's public interface.
//!
//! Nothing here is periodic: these tests pin the kernels the lattice sums are
//! made of to the engine that the molecular golden energies validate.

use super::*;
use crate::linalg::{CMatrix, Cholesky};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, df};
use qemicore_mol::{Atom, Molecule, Point};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, -0.2, 0.3)).expect("O"),
            Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
            Atom::new("H", Point::bohr(0.2, -1.43, 1.11)).expect("H"),
        ],
        0,
        1,
    )
    .expect("water")
}

fn shells(basis: &BasisSet) -> Vec<ShellData> {
    basis.shells.iter().map(ShellData::new).collect()
}

fn ao2(block: Vec<f64>, a: &ShellData, b: &ShellData) -> Vec<f64> {
    let mut dims = [a.ncart(), b.ncart()];
    to_ao(to_ao(block, &mut dims, 0, a), &mut dims, 1, b)
}

/// Overlap and kinetic blocks equal the engine's matrices, for s, p and both
/// Cartesian and spherical d shells.
#[test]
fn overlap_and_kinetic_blocks_match_the_molecular_engine() {
    let mol = water();
    for name in ["cc-pVDZ", "6-31G*"] {
        let basis = BasisSet::build(name, &mol).expect("basis");
        let ctx = Ctx::new();
        let engine = MdEngine::new();
        let s = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        let t = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )
            .expect("kinetic");
        let data = shells(&basis);
        let offsets = basis.shell_offsets();
        let mut worst = 0.0_f64;
        for (i, a) in data.iter().enumerate() {
            for (j, b) in data.iter().enumerate() {
                let dist = pair(a, a.centre, b, b.centre, 2, 0.0);
                let (so, to) = overlap_kinetic(&dist, a, b);
                let (so, to) = (ao2(so, a, b), ao2(to, a, b));
                for x in 0..a.size {
                    for y in 0..b.size {
                        let (mu, nu) = (offsets[i] + x, offsets[j] + y);
                        worst = worst.max((so[x * b.size + y] - s.get(mu, nu)).abs());
                        worst = worst.max((to[x * b.size + y] - t.get(mu, nu)).abs());
                    }
                }
            }
        }
        assert!(
            worst < 1e-12,
            "{name}: worst overlap/kinetic deviation {worst:e}"
        );
    }
}

/// The point-charge limit of the Coulomb kernel is the nuclear attraction.
#[test]
fn point_charge_attraction_matches_the_molecular_engine() {
    let mol = water();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let v = MdEngine::new()
        .one_electron(
            &Ctx::new(),
            &mol,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .expect("attraction");
    let data = shells(&basis);
    let offsets = basis.shell_offsets();
    let mut scratch = Scratch::default();
    let mut worst = 0.0_f64;
    for (i, a) in data.iter().enumerate() {
        for (j, b) in data.iter().enumerate() {
            let dist = pair(a, a.centre, b, b.centre, 0, 0.0);
            let mut block = vec![0.0; a.ncart() * b.ncart()];
            for atom in &mol.atoms {
                let centre = [atom.position.x, atom.position.y, atom.position.z];
                let nucleus = ShellData::point(centre, -f64::from(atom.z));
                coulomb(
                    &dist,
                    a,
                    b,
                    &single(&nucleus, centre),
                    &nucleus,
                    centre,
                    &mut block,
                    &mut scratch,
                );
            }
            let block = ao2(block, a, b);
            for x in 0..a.size {
                for y in 0..b.size {
                    let want = v.get(offsets[i] + x, offsets[j] + y);
                    worst = worst.max((block[x * b.size + y] - want).abs());
                }
            }
        }
    }
    assert!(
        worst < 1e-11,
        "worst nuclear attraction deviation {worst:e}"
    );
}

/// Three- and two-centre Coulomb blocks reproduce the molecular density fit:
/// `(μν|P) J⁻¹ (P|λσ)` built here equals `Σ_P B_P B_P` from `df::fit`, with a
/// spherical auxiliary basis that reaches `l = 4`.
#[test]
fn coulomb_blocks_reproduce_the_molecular_density_fit() {
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let auxiliary = BasisSet::build("def2-universal-JKFIT", &mol).expect("auxiliary");
    assert!(
        auxiliary.shells.iter().any(|s| s.l == 4),
        "no g shell to test"
    );
    let fitted = df::fit(&Ctx::new(), &basis, &auxiliary).expect("fit");
    let (orbital, aux) = (shells(&basis), shells(&auxiliary));
    let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
    let (n, naux) = (basis.n_functions(), auxiliary.n_functions());
    let unit = ShellData::point([0.0; 3], 1.0);
    let mut scratch = Scratch::default();

    let mut metric = CMatrix::zeros(naux, naux);
    for (p, a) in aux.iter().enumerate() {
        for (q, b) in aux.iter().enumerate() {
            let mut block = vec![0.0; a.ncart() * b.ncart()];
            let (bra, ket) = (single(a, a.centre), single(b, b.centre));
            coulomb(&bra, a, &unit, &ket, b, b.centre, &mut block, &mut scratch);
            let block = ao2(block, a, b);
            for x in 0..a.size {
                for y in 0..b.size {
                    let value = C::real(block[x * b.size + y]);
                    metric.set(aux_offsets[p] + x, aux_offsets[q] + y, value);
                }
            }
        }
    }
    assert!(
        metric.anti_hermitian_norm() < 1e-10,
        "the metric is not symmetric"
    );
    let mut three = vec![C::ZERO; naux * n * n];
    for (i, a) in orbital.iter().enumerate() {
        for (j, b) in orbital.iter().enumerate() {
            let dist = pair(a, a.centre, b, b.centre, 0, 0.0);
            for (p, c) in aux.iter().enumerate() {
                let mut block = vec![0.0; a.ncart() * b.ncart() * c.ncart()];
                coulomb(
                    &dist,
                    a,
                    b,
                    &single(c, [9.0; 3]),
                    c,
                    c.centre,
                    &mut block,
                    &mut scratch,
                );
                let mut dims = [a.ncart(), b.ncart(), c.ncart()];
                let block = to_ao(block, &mut dims, 0, a);
                let block = to_ao(block, &mut dims, 1, b);
                let block = to_ao(block, &mut dims, 2, c);
                for x in 0..a.size {
                    for y in 0..b.size {
                        for z in 0..c.size {
                            let row = aux_offsets[p] + z;
                            let at = (offsets[i] + x) * n + offsets[j] + y;
                            three[row * n * n + at] = C::real(block[(x * b.size + y) * c.size + z]);
                        }
                    }
                }
            }
        }
    }
    metric.hermitize();
    let largest = (0..naux)
        .map(|p| metric.get(p, p).re)
        .fold(0.0_f64, f64::max);
    let factor = Cholesky::factor(&metric, 1e-10 * largest).expect("cholesky");
    let rank = factor.pivots.len();
    let mut b = vec![C::ZERO; rank * n * n];
    let mut column = vec![C::ZERO; rank];
    for pair in 0..n * n {
        factor.forward(&three, n * n, pair, &mut column);
        for (r, &value) in column.iter().enumerate() {
            b[r * n * n + pair] = value;
        }
    }
    let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
    for bra in 0..n * n {
        for ket in 0..n * n {
            let mine: f64 = (0..rank)
                .map(|r| b[r * n * n + bra].re * b[r * n * n + ket].re)
                .sum();
            let theirs = fitted.integral(bra / n, bra % n, ket / n, ket % n);
            worst = worst.max((mine - theirs).abs());
            scale = scale.max(theirs.abs());
        }
    }
    assert!(
        scale > 1.0,
        "the reference integrals are too small to test against"
    );
    assert!(worst < 1e-7, "worst fitted integral deviation {worst:e}");
}

/// The pair Fourier transform against three independent references: its
/// value at zero is the overlap, its first derivative the dipole integral and
/// its second the second moment, all from the molecular engine; and for two s
/// primitives it is a closed form at any wavevector.
#[test]
fn the_pair_fourier_transform_has_the_engine_moments() {
    let mol = water();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let get = |op| {
        engine
            .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
            .expect("moment")
    };
    let s = get(OneElectronOperator::Overlap);
    let x = get(OneElectronOperator::Dipole(Axis::Y));
    let xx = get(OneElectronOperator::SecondMoment(Axis::Y, Axis::Y));
    let data = shells(&basis);
    let offsets = basis.shell_offsets();
    let h = 1e-3;
    let points = [[0.0, 0.0, 0.0], [0.0, h, 0.0], [0.0, -h, 0.0]];
    let mut worst = [0.0_f64; 3];
    for (i, a) in data.iter().enumerate() {
        for (j, b) in data.iter().enumerate() {
            let dist = pair(a, a.centre, b, b.centre, 0, 0.0);
            let mut block = vec![C::ZERO; a.ncart() * b.ncart() * 3];
            fourier(&dist, a, b, &points, &mut block);
            let mut dims = [a.ncart(), b.ncart(), 3];
            let block = to_ao(to_ao(block, &mut dims, 0, a), &mut dims, 1, b);
            for p in 0..a.size {
                for q in 0..b.size {
                    let (mu, nu) = (offsets[i] + p, offsets[j] + q);
                    let at = (p * b.size + q) * 3;
                    let (zero, plus, minus) = (block[at], block[at + 1], block[at + 2]);
                    worst[0] = worst[0].max((zero.re - s.get(mu, nu)).abs().max(zero.im.abs()));
                    // ρ̃(k) = ⟨1⟩ − ik⟨y⟩ − ½k²⟨y²⟩ + …
                    let first = (plus.im - minus.im) / (2.0 * h);
                    worst[1] = worst[1].max((first + x.get(mu, nu)).abs());
                    let second = (plus.re + minus.re - 2.0 * zero.re) / (h * h);
                    worst[2] = worst[2].max((second + xx.get(mu, nu)).abs());
                }
            }
        }
    }
    assert!(worst[0] < 1e-12, "value at zero deviates by {:e}", worst[0]);
    assert!(
        worst[1] < 1e-5,
        "first derivative deviates by {:e}",
        worst[1]
    );
    assert!(
        worst[2] < 1e-4,
        "second derivative deviates by {:e}",
        worst[2]
    );

    // exp(−a|r−A|²) exp(−b|r−B|²): K (π/p)^{3/2} exp(−k²/4p) exp(−ik·P).
    let (ea, eb) = (0.7, 1.3);
    let (ca, cb) = ([0.1, 0.2, -0.3], [0.4, -0.5, 0.6]);
    let unit = ShellData::point([0.0; 3], 1.0);
    let (a, b) = (
        unit.with_prims(vec![(ea, 1.0)]),
        unit.with_prims(vec![(eb, 1.0)]),
    );
    let k = [0.9, -1.7, 2.3];
    let mut out = vec![C::ZERO];
    fourier(&pair(&a, ca, &b, cb, 0, 0.0), &a, &b, &[k], &mut out);
    let p = ea + eb;
    let r2: f64 = (0..3).map(|d| (ca[d] - cb[d]) * (ca[d] - cb[d])).sum();
    let k2: f64 = k.iter().map(|v| v * v).sum();
    let centre: f64 = (0..3).map(|d| k[d] * (ea * ca[d] + eb * cb[d]) / p).sum();
    let amplitude = (-ea * eb / p * r2).exp() * (PI / p).powf(1.5) * (-k2 / (4.0 * p)).exp();
    let want = C::new(amplitude * centre.cos(), -amplitude * centre.sin());
    assert!(
        (out[0] - want).abs() < 1e-14,
        "closed form: {:?} against {want:?}",
        out[0]
    );
}

/// A molecule whose vendored triple-ζ set carries f shells on the heavy atom
/// and d shells on hydrogen, spherical as distributed or with every shell
/// made Cartesian.
fn with_f_shells(cartesian: bool) -> (Molecule, BasisSet) {
    let mol = water();
    let mut basis = BasisSet::build("cc-pVTZ", &mol).expect("basis");
    if cartesian {
        for shell in &mut basis.shells {
            shell.pure = false;
        }
    }
    assert!(basis.shells.iter().any(|s| s.l == 3 && s.pure != cartesian));
    (mol, basis)
}

/// Overlap, kinetic and point-charge attraction blocks with f shells equal
/// the molecular engine's matrices, for spherical and for Cartesian f.
#[test]
fn f_shell_one_electron_blocks_match_the_molecular_engine() {
    for cartesian in [false, true] {
        let (mol, basis) = with_f_shells(cartesian);
        let ctx = Ctx::new();
        let engine = MdEngine::new();
        let get = |op| {
            engine
                .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
                .expect("matrix")
        };
        let s = get(OneElectronOperator::Overlap);
        let t = get(OneElectronOperator::Kinetic);
        let v = get(OneElectronOperator::NuclearAttraction);
        let data = shells(&basis);
        let offsets = basis.shell_offsets();
        let mut scratch = Scratch::default();
        // Worst deviation over the blocks with an f shell, and over the rest.
        let (mut with_f, mut without) = ([0.0_f64; 3], [0.0_f64; 3]);
        for (i, a) in data.iter().enumerate() {
            for (j, b) in data.iter().enumerate() {
                let dist = pair(a, a.centre, b, b.centre, 2, 0.0);
                let (so, to) = overlap_kinetic(&dist, a, b);
                let (so, to) = (ao2(so, a, b), ao2(to, a, b));
                let dist = pair(a, a.centre, b, b.centre, 0, 0.0);
                let mut block = vec![0.0; a.ncart() * b.ncart()];
                for atom in &mol.atoms {
                    let centre = [atom.position.x, atom.position.y, atom.position.z];
                    let nucleus = ShellData::point(centre, -f64::from(atom.z));
                    let ket = single(&nucleus, centre);
                    coulomb(
                        &dist,
                        a,
                        b,
                        &ket,
                        &nucleus,
                        centre,
                        &mut block,
                        &mut scratch,
                    );
                }
                let vo = ao2(block, a, b);
                let worst = if a.l == 3 || b.l == 3 {
                    &mut with_f
                } else {
                    &mut without
                };
                for x in 0..a.size {
                    for y in 0..b.size {
                        let (mu, nu) = (offsets[i] + x, offsets[j] + y);
                        let at = x * b.size + y;
                        worst[0] = worst[0].max((so[at] - s.get(mu, nu)).abs());
                        worst[1] = worst[1].max((to[at] - t.get(mu, nu)).abs());
                        worst[2] = worst[2].max((vo[at] - v.get(mu, nu)).abs());
                    }
                }
            }
        }
        println!(
            "cartesian {cartesian}: S, T, V within {:.1e}, {:.1e}, {:.1e} with an f shell; \
             {:.1e}, {:.1e}, {:.1e} without",
            with_f[0], with_f[1], with_f[2], without[0], without[1], without[2]
        );
        assert!(with_f[0] < 1e-13 && with_f[1] < 1e-12, "{with_f:?}");
        assert!(with_f[2] < 1e-12, "{with_f:?}");
    }
}

/// Three- and two-centre Coulomb blocks with f orbital shells on two centres
/// reproduce the molecular density fit over a spherical auxiliary set that
/// reaches `l = 4`: the Hermite Coulomb table at its highest admitted order,
/// `3 + 3 + 4`.
#[test]
#[allow(clippy::too_many_lines)] // Metric, three-index blocks, fit and comparison: in order.
fn f_shell_coulomb_blocks_reproduce_the_molecular_density_fit() {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.1, -0.2, 0.3)).expect("H"),
            Atom::new("H", Point::bohr(0.4, 0.9, 1.3)).expect("H"),
        ],
        0,
        1,
    )
    .expect("H2");
    // cc-pVQZ on hydrogen is 4s3p2d1f. Every shell of the first atom, and
    // the f shell and one s shell of the second, keep the test small.
    let mut basis = BasisSet::build("cc-pVQZ", &mol).expect("basis");
    let mut kept_s = false;
    basis.shells.retain(|s| {
        let first_s = s.l == 0 && !kept_s;
        kept_s |= s.atom == 1 && first_s;
        s.atom == 0 || s.l == 3 || first_s
    });
    // The second f shell is Cartesian: both kinds meet every auxiliary shell.
    basis.shells.last_mut().expect("shell").pure = false;
    assert_eq!(basis.shells.iter().filter(|s| s.l == 3).count(), 2);
    let auxiliary = BasisSet::build("cc-pVQZ-RIFIT", &mol).expect("auxiliary");
    assert!(auxiliary.shells.iter().any(|s| s.l == 4));
    let fitted = df::fit(&Ctx::new(), &basis, &auxiliary).expect("fit");
    let (orbital, aux) = (shells(&basis), shells(&auxiliary));
    let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
    let (n, naux) = (basis.n_functions(), auxiliary.n_functions());
    let unit = ShellData::point([0.0; 3], 1.0);
    let mut scratch = Scratch::default();

    let mut metric = CMatrix::zeros(naux, naux);
    for (p, a) in aux.iter().enumerate() {
        for (q, b) in aux.iter().enumerate() {
            let mut block = vec![0.0; a.ncart() * b.ncart()];
            let (bra, ket) = (single(a, a.centre), single(b, b.centre));
            coulomb(&bra, a, &unit, &ket, b, b.centre, &mut block, &mut scratch);
            let block = ao2(block, a, b);
            for x in 0..a.size {
                for y in 0..b.size {
                    let value = C::real(block[x * b.size + y]);
                    metric.set(aux_offsets[p] + x, aux_offsets[q] + y, value);
                }
            }
        }
    }
    let mut three = vec![C::ZERO; naux * n * n];
    for (i, a) in orbital.iter().enumerate() {
        for (j, b) in orbital.iter().enumerate() {
            let dist = pair(a, a.centre, b, b.centre, 0, 0.0);
            for (p, c) in aux.iter().enumerate() {
                let mut block = vec![0.0; a.ncart() * b.ncart() * c.ncart()];
                let ket = single(c, c.centre);
                coulomb(&dist, a, b, &ket, c, c.centre, &mut block, &mut scratch);
                let mut dims = [a.ncart(), b.ncart(), c.ncart()];
                let block = to_ao(block, &mut dims, 0, a);
                let block = to_ao(block, &mut dims, 1, b);
                let block = to_ao(block, &mut dims, 2, c);
                for x in 0..a.size {
                    for y in 0..b.size {
                        for z in 0..c.size {
                            let row = aux_offsets[p] + z;
                            let at = (offsets[i] + x) * n + offsets[j] + y;
                            three[row * n * n + at] = C::real(block[(x * b.size + y) * c.size + z]);
                        }
                    }
                }
            }
        }
    }
    metric.hermitize();
    let largest = (0..naux)
        .map(|p| metric.get(p, p).re)
        .fold(0.0_f64, f64::max);
    let factor = Cholesky::factor(&metric, 1e-10 * largest).expect("cholesky");
    let rank = factor.pivots.len();
    let mut b = vec![0.0; rank * n * n];
    let mut column = vec![C::ZERO; rank];
    for pair in 0..n * n {
        factor.forward(&three, n * n, pair, &mut column);
        for (r, &value) in column.iter().enumerate() {
            b[r * n * n + pair] = value.re;
        }
    }
    // Which functions belong to an f shell.
    let mut is_f = vec![false; n];
    for (shell, &offset) in orbital.iter().zip(&offsets) {
        for slot in &mut is_f[offset..offset + shell.size] {
            *slot = shell.l == 3;
        }
    }
    let (mut worst, mut scale, mut all_f) = (0.0_f64, 0.0_f64, 0.0_f64);
    for bra in 0..n * n {
        for ket in bra..n * n {
            let any_f = is_f[bra / n] || is_f[bra % n] || is_f[ket / n] || is_f[ket % n];
            if !any_f {
                continue;
            }
            let mine: f64 = (0..rank)
                .map(|r| b[r * n * n + bra] * b[r * n * n + ket])
                .sum();
            let theirs = fitted.integral(bra / n, bra % n, ket / n, ket % n);
            worst = worst.max((mine - theirs).abs());
            scale = scale.max(theirs.abs());
            if is_f[bra / n] && is_f[bra % n] && is_f[ket / n] && is_f[ket % n] {
                all_f = all_f.max(theirs.abs());
            }
        }
    }
    println!(
        "{n} functions over {naux} auxiliary (rank {rank}): fitted integrals with an f index \
         within {worst:.1e} of the molecular fit (largest {scale:.3}, largest (ff|ff) {all_f:.3})"
    );
    assert!(scale > 0.3 && all_f > 0.3, "nothing to test against");
    assert!(worst < 1e-7, "worst fitted integral deviation {worst:e}");
}

/// The Fourier transform of an f shell and of pairs holding one: closed forms
/// for the two kinds of Cartesian f primitive, and the overlap, dipole and
/// second-moment integrals of the molecular engine as its value and first
/// two derivatives at zero.
#[test]
fn f_shell_fourier_transforms_have_their_closed_forms_and_moments() {
    // N x y z e^{-a r²} → N (i k_x k_y k_z / 8a³) (π/a)^{3/2} e^{-k²/4a};
    // N x³ e^{-a r²}   → N i (k_x³/8a³ − 3k_x/4a²) (π/a)^{3/2} e^{-k²/4a}.
    let a = 0.9;
    let centre = Point::bohr(0.0, 0.0, 0.0);
    let shell = qemicore_basis::Shell::new(3, vec![a], &[1.0], centre, 0).expect("f");
    let data = ShellData::new(&shell);
    let unit = ShellData::point([0.0; 3], 1.0);
    let k = [0.9, -1.7, 2.3];
    let mut out = vec![C::ZERO; data.ncart()];
    fourier(&single(&data, [0.0; 3]), &data, &unit, &[k], &mut out);
    let mut dims = [data.ncart(), 1];
    let out = to_ao(out, &mut dims, 0, &data);
    let k2: f64 = k.iter().map(|v| v * v).sum();
    let envelope = shell.coefficients[0] * (PI / a).powf(1.5) * (-k2 / (4.0 * a)).exp();
    let mut checked = 0;
    for (index, (i, j, l)) in cartesian_components(3).into_iter().enumerate() {
        let norm = shell.component_norm(i, j, l);
        let comp = [i, j, l];
        let want = if comp == [1, 1, 1] {
            k[0] * k[1] * k[2] / (8.0 * a * a * a)
        } else if let Some(axis) = comp.iter().position(|&n| n == 3) {
            k[axis].powi(3) / (8.0 * a * a * a) - 3.0 * k[axis] / (4.0 * a * a)
        } else {
            continue;
        };
        let want = C::new(0.0, norm * envelope * want);
        assert!(
            (out[index] - want).abs() < 1e-15,
            "{comp:?}: {:?} against {want:?}",
            out[index]
        );
        checked += 1;
    }
    assert_eq!(checked, 4);

    let (mol, basis) = with_f_shells(false);
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let get = |op| {
        engine
            .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
            .expect("moment")
    };
    let s = get(OneElectronOperator::Overlap);
    let x = get(OneElectronOperator::Dipole(Axis::Y));
    let xx = get(OneElectronOperator::SecondMoment(Axis::Y, Axis::Y));
    let data = shells(&basis);
    let offsets = basis.shell_offsets();
    let h = 1e-3;
    let points = [[0.0, 0.0, 0.0], [0.0, h, 0.0], [0.0, -h, 0.0]];
    let mut worst = [0.0_f64; 3];
    for (i, a) in data.iter().enumerate() {
        for (j, b) in data.iter().enumerate() {
            if a.l != 3 && b.l != 3 {
                continue;
            }
            let dist = pair(a, a.centre, b, b.centre, 0, 0.0);
            let mut block = vec![C::ZERO; a.ncart() * b.ncart() * 3];
            fourier(&dist, a, b, &points, &mut block);
            let mut dims = [a.ncart(), b.ncart(), 3];
            let block = to_ao(to_ao(block, &mut dims, 0, a), &mut dims, 1, b);
            for p in 0..a.size {
                for q in 0..b.size {
                    let (mu, nu) = (offsets[i] + p, offsets[j] + q);
                    let at = (p * b.size + q) * 3;
                    let (zero, plus, minus) = (block[at], block[at + 1], block[at + 2]);
                    worst[0] = worst[0].max((zero.re - s.get(mu, nu)).abs().max(zero.im.abs()));
                    let first = (plus.im - minus.im) / (2.0 * h);
                    worst[1] = worst[1].max((first + x.get(mu, nu)).abs());
                    let second = (plus.re + minus.re - 2.0 * zero.re) / (h * h);
                    worst[2] = worst[2].max((second + xx.get(mu, nu)).abs());
                }
            }
        }
    }
    println!("f-shell pair transforms: value, slope, curvature within {worst:?}");
    assert!(worst[0] < 1e-12 && worst[1] < 1e-5 && worst[2] < 1e-4);
}
