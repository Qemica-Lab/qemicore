use super::*;
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_mol::{Atom, Point};

const ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

/// A classical pair force field whose reference geometry is an exact minimum:
/// every pair sits at its reference distance, with a stiffness that decays
/// exponentially with that distance and Morse-like cubic and quartic terms.
/// Its Hessian has the locality O1NumHess relies on (stiff near blocks,
/// exponentially weaker far ones) without being artificially sparse, and its
/// gradient is analytic, so size-scaling runs cost nothing.
struct ForceField {
    reference: Vec<[f64; 3]>,
}

impl ForceField {
    fn new(mol: &Molecule) -> Self {
        Self {
            reference: mol
                .atoms
                .iter()
                .map(|a| [a.position.x, a.position.y, a.position.z])
                .collect(),
        }
    }

    fn evaluate(&self, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let n = mol.atoms.len();
        let mut e = 0.0;
        let mut g = vec![[0.0; 3]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let r0 = dist(self.reference[i], self.reference[j]);
                let k = 0.4 * (-(r0 - 2.0)).exp();
                let (p, q) = (mol.atoms[i].position, mol.atoms[j].position);
                let v = [q.x - p.x, q.y - p.y, q.z - p.z];
                let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let x = r - r0;
                e += k * (0.5 * x * x - 0.5 * x * x * x + 0.3 * x.powi(4));
                let de = k * (x - 1.5 * x * x + 1.2 * x.powi(3)) / r;
                for c in 0..3 {
                    g[j][c] += de * v[c];
                    g[i][c] -= de * v[c];
                }
            }
        }
        (e, g)
    }
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// All-trans n-alkane, C_nH_{2n+2}, idealized geometry.
fn alkane(carbons: usize) -> Molecule {
    let (cc, ch) = (1.54 * ANGSTROM, 1.09 * ANGSTROM);
    let half = 56.0_f64.to_radians();
    let (dx, dy) = (cc * half.sin(), cc * half.cos());
    let mut atoms = Vec::new();
    for i in 0..carbons {
        let s = if i % 2 == 0 { 0.5 } else { -0.5 };
        let c = [i as f64 * dx, s * dy, 0.0];
        atoms.push(Atom::new("C", Point::bohr(c[0], c[1], c[2])).unwrap());
        let up = if s > 0.0 { 1.0 } else { -1.0 };
        for z in [-1.0, 1.0] {
            let d = [0.0, up * 0.5774, z * 0.8165];
            atoms.push(
                Atom::new(
                    "H",
                    Point::bohr(c[0] + ch * d[0], c[1] + ch * d[1], c[2] + ch * d[2]),
                )
                .unwrap(),
            );
        }
        let ends: &[f64] = match (i == 0, i + 1 == carbons) {
            (true, true) => &[-1.0, 1.0],
            (true, false) => &[-1.0],
            (false, true) => &[1.0],
            (false, false) => &[],
        };
        for &out in ends {
            let d = [out * 0.9428, -up * 0.3333, 0.0];
            atoms.push(
                Atom::new(
                    "H",
                    Point::bohr(c[0] + ch * d[0], c[1] + ch * d[1], c[2] + ch * d[2]),
                )
                .unwrap(),
            );
        }
    }
    Molecule::new(atoms, 0, 1).unwrap()
}

/// Sorted vibrational wavenumbers of a Cartesian Hessian.
fn spectrum(ctx: &Ctx, mol: &Molecule, h: &Matrix<f64>) -> Vec<f64> {
    crate::vibrations::run(ctx, mol, h).unwrap().wavenumbers
}

fn errors(a: &[f64], b: &[f64]) -> (f64, f64) {
    let diffs: Vec<f64> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect();
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    (mean, diffs.iter().fold(0.0, |m: f64, v| m.max(*v)))
}

/// On small molecules O1NumHess probes the whole space (its neighbourhoods
/// cover every atom), so it is a single-sided Hessian in a rotated basis:
/// fewer than 3N gradients, frequencies close to central differences.
#[test]
fn small_molecules_match_central_differences_with_fewer_gradients() {
    let ctx = Ctx::new();
    for carbons in [1, 2] {
        let mol = alkane(carbons);
        let ff = ForceField::new(&mol);
        let oracle = |_: &Ctx, m: &Molecule| Ok(ff.evaluate(m));
        let central = crate::hessian::build(&ctx, &mol, 5e-3, oracle).unwrap();
        let exact = crate::hessian::build(&ctx, &mol, 1e-4, oracle).unwrap();
        let o1 = run(&ctx, &mol, Settings::default(), None, oracle).unwrap();
        let n = 3 * mol.atoms.len();
        assert!(o1.gradients < n, "{} gradients for 3N = {n}", o1.gradients);
        let reference = spectrum(&ctx, &mol, &exact.matrix);
        let (mad, max) = errors(&spectrum(&ctx, &mol, &o1.matrix), &reference);
        let (mad_c, _) = errors(&spectrum(&ctx, &mol, &central.matrix), &reference);
        eprintln!(
            "C{carbons}: {} atoms, O1NumHess {} gradients (6N = {}), MAD {mad:.3} max {max:.3} cm-1; central MAD {mad_c:.4}",
            mol.atoms.len(),
            o1.gradients,
            6 * mol.atoms.len()
        );
        assert!(max < 15.0, "max error {max:.3} cm-1");
        assert!(o1.translational_residual < 1e-3);
    }
}

/// The gradient count saturates with size while 6N grows, and the
/// frequencies stay accurate: the claim the method is built on, measured
/// on a force field where full references are free.
#[test]
fn gradient_count_saturates_with_chain_length() {
    let ctx = Ctx::new();
    let mut counts = Vec::new();
    for carbons in [4, 8, 12] {
        let mol = alkane(carbons);
        let ff = ForceField::new(&mol);
        let oracle = |_: &Ctx, m: &Molecule| Ok(ff.evaluate(m));
        let exact = crate::hessian::build(&ctx, &mol, 1e-4, oracle).unwrap();
        let start = std::time::Instant::now();
        let o1 = run(&ctx, &mol, Settings::default(), None, oracle).unwrap();
        let (mad, max) = errors(
            &spectrum(&ctx, &mol, &o1.matrix),
            &spectrum(&ctx, &mol, &exact.matrix),
        );
        eprintln!(
            "C{carbons}H{}: {} atoms, {} gradients (6N = {}), {} local, {} negative probes, MAD {mad:.3} max {max:.3} cm-1, fit {:.2e} corr {:.2e} ({} it), {:.1} s",
            2 * carbons + 2,
            mol.atoms.len(),
            o1.gradients,
            6 * mol.atoms.len(),
            o1.local_directions,
            o1.negative_probes,
            o1.fit_residual,
            o1.correction_residual,
            o1.correction_iterations,
            start.elapsed().as_secs_f64()
        );
        counts.push((mol.atoms.len(), o1.gradients));
        assert!(
            mad < 5.0 && max < 40.0,
            "C{carbons}: MAD {mad:.3} max {max:.3}"
        );
    }
    let (first, last) = (counts[0], counts[counts.len() - 1]);
    assert!(last.1 < 6 * last.0 / 3, "{last:?}");
    // From 4 to 12 carbons the atom count nearly triples; the gradient count
    // must grow far less.
    assert!((last.1 as f64) < 1.6 * first.1 as f64, "{counts:?}");
}

#[test]
fn the_model_hessian_is_translation_invariant_and_positive() {
    let ctx = Ctx::new();
    let mol = alkane(2);
    let h = model_hessian(&mol).unwrap();
    let n = 3 * mol.atoms.len();
    for i in 0..n {
        for axis in 0..3 {
            let s: f64 = (0..mol.atoms.len()).map(|b| h.get(i, 3 * b + axis)).sum();
            assert!(s.abs() < 1e-12);
        }
    }
    let (values, _) = probe::eigh_scaled(&ctx, &h).unwrap();
    assert!(values.iter().all(|v| *v > -1e-12));
    let _ = WAVENUMBERS_PER_HARTREE;
}

#[test]
fn invalid_settings_are_refused() {
    let ctx = Ctx::new();
    let mol = alkane(1);
    let ff = ForceField::new(&mol);
    let bad = Settings {
        step: 0.0,
        ..Settings::default()
    };
    assert!(run(&ctx, &mol, bad, None, |_, m| Ok(ff.evaluate(m))).is_err());
    assert!(
        run(
            &ctx,
            &mol,
            Settings::default(),
            Some(&[[0.0; 3]]),
            |_, m| Ok(ff.evaluate(m))
        )
        .is_err()
    );
}
