use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Molecule};
use std::sync::Arc;

const FIRST: [[f64; 3]; 3] = [[0.2, -0.3, 0.1], [-0.4, 0.1, 0.2], [0.3, 0.2, -0.1]];
const SECOND: [[f64; 3]; 3] = [[-0.1, 0.4, 0.2], [0.3, -0.2, 0.1], [0.1, 0.3, -0.4]];

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(0.4, 1.3, 1.4)).unwrap(),
            Atom::new("H", Point::bohr(-0.3, -1.5, 1.1)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn moved(p: Point, u: [f64; 3], step: f64) -> Point {
    Point::bohr(p.x + step * u[0], p.y + step * u[1], p.z + step * u[2])
}

fn channels(x: HyperDual) -> [f64; 4] {
    [
        x.value.value,
        x.value.derivative,
        x.derivative.value,
        x.derivative.derivative,
    ]
}

#[test]
fn both_first_channels_and_mixed_weights_match_two_displaced_first_derivatives() {
    let ctx = Ctx::new();
    let mol = molecule();
    let partition = Partition::new(&mol);
    let mut prepared = Direction::new(&ctx, &partition, &FIRST, &SECOND).unwrap();
    let first = super::super::Direction::new(&partition, &FIRST);
    let second = super::super::Direction::new(&partition, &SECOND);
    let mut scratch = super::super::DirectionScratch::new(3);
    let mut largest = 0_f64;
    for (owner, &second_owner) in SECOND.iter().enumerate() {
        for point in [
            Point::bohr(0.3, 0.9, 0.4),
            Point::bohr(-0.6, -0.7, 0.8),
            Point::bohr(2.1, 0.4, -0.6),
        ] {
            let actual = prepared.weight(owner, point).unwrap();
            let a = first.weight(owner, point, &mut scratch);
            let b = second.weight(owner, point, &mut scratch);
            assert_eq!(
                actual.value.value.to_bits(),
                partition.weight(owner, point).to_bits()
            );
            assert_eq!(actual.value.derivative.to_bits(), a.derivative.to_bits());
            assert!((actual.derivative.value - b.derivative).abs() < 2e-14);
            largest = largest.max(actual.derivative.derivative.abs());
            // Predetermined mixed-derivative gate at BOTH displacement steps.
            for step in [2e-5, 1e-5] {
                let displaced = |sign: f64| {
                    let mut shifted = mol.clone();
                    for (atom, direction) in shifted.atoms.iter_mut().zip(SECOND) {
                        atom.position = moved(atom.position, direction, sign * step);
                    }
                    let partition = Partition::new(&shifted);
                    let direction = super::super::Direction::new(&partition, &FIRST);
                    direction
                        .weight(
                            owner,
                            moved(point, second_owner, sign * step),
                            &mut super::super::DirectionScratch::new(3),
                        )
                        .derivative
                };
                let fd = (displaced(1.) - displaced(-1.)) / (2. * step);
                assert!(
                    (fd - actual.derivative.derivative).abs() < 1e-8 + 1e-7 * fd.abs(),
                    "owner {owner}, step {step}: mixed {} vs {fd}",
                    actual.derivative.derivative
                );
            }
        }
    }
    assert!(largest > 1e-3);
}

#[test]
fn independent_midpoint_identity_and_nuclear_limits() {
    let ctx = Ctx::new();
    let a = 1.3;
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-a, 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(a, 0., 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let partition = Partition::new(&mol);
    let seed = [[1., 0., 0.], [0.; 3]];
    let mut prepared = Direction::new(&ctx, &partition, &seed, &seed).unwrap();
    let x = prepared.weight(0, Point::bohr(0., 0., 0.)).unwrap();
    // mu(t)=t/(2a-t); f(f(f(mu)))'(0)=27/8, its second derivative is zero.
    for (actual, expected) in channels(x).into_iter().zip([
        0.5,
        -27. / (32. * a),
        -27. / (32. * a),
        -27. / (32. * a * a),
    ]) {
        assert!((actual - expected).abs() < 2e-14);
    }
    for owner in 0..2 {
        for (atom, site) in mol.atoms.iter().enumerate() {
            assert_eq!(
                channels(prepared.weight(owner, site.position).unwrap()).map(f64::to_bits),
                [if owner == atom { 1. } else { 0. }, 0., 0., 0.].map(f64::to_bits)
            );
        }
    }
    let atom = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let partition = Partition::new(&atom);
    let mut prepared = Direction::new(&ctx, &partition, &FIRST[..1], &SECOND[..1]).unwrap();
    assert_eq!(
        channels(prepared.weight(0, Point::bohr(1., 2., 3.)).unwrap()).map(f64::to_bits),
        [1., 0., 0., 0.].map(f64::to_bits)
    );
}

#[test]
fn direction_symmetry_scaling_translation_and_thread_bits() {
    let ctx = Ctx::new();
    let partition = Partition::new(&molecule());
    let point = Point::bohr(0.3, 0.9, 0.4);
    let mut ab = Direction::new(&ctx, &partition, &FIRST, &SECOND).unwrap();
    let mut ba = Direction::new(&ctx, &partition, &SECOND, &FIRST).unwrap();
    let scaled = FIRST.map(|u| u.map(|x| -3. * x));
    let mut scale = Direction::new(&ctx, &partition, &scaled, &SECOND).unwrap();
    let translation = [[0.7, -0.3, 0.1]; 3];
    let mut translate = Direction::new(&ctx, &partition, &translation, &SECOND).unwrap();
    for owner in 0..3 {
        let a = ab.weight(owner, point).unwrap();
        let b = ba.weight(owner, point).unwrap();
        assert!((a.derivative.derivative - b.derivative.derivative).abs() < 2e-12);
        assert!(
            (scale.weight(owner, point).unwrap().derivative.derivative
                + 3. * a.derivative.derivative)
                .abs()
                < 3e-12
        );
        let t = translate.weight(owner, point).unwrap();
        assert!(t.value.derivative.abs() < 2e-14 && t.derivative.derivative.abs() < 2e-14);
    }
    let sample = || {
        use rayon::prelude::*;
        (0..12)
            .into_par_iter()
            .map(|i| {
                let local = Ctx::new();
                let mut prepared = Direction::new(&local, &partition, &FIRST, &SECOND).unwrap();
                channels(prepared.weight(i % 3, point).unwrap()).map(f64::to_bits)
            })
            .collect::<Vec<_>>()
    };
    let expected = sample();
    for threads in [1, 2, 8] {
        assert_eq!(
            expected,
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(sample)
        );
    }
}

struct CancelAtEntry(Ctx);
impl ProgressSink for CancelAtEntry {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("becke-mixed-prepare") && matches!(event.detail, Detail::Enter) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn retained_exact_short_memory_and_live_cancellation() {
    let mol = Molecule::new(
        (0..MAX_ATOMS)
            .map(|i| Atom::new("H", Point::bohr(i as f64 * 2., 0., 0.)).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let partition = Partition::new(&mol);
    let first = vec![[0.1, -0.2, 0.3]; MAX_ATOMS];
    let second = vec![[0.3, 0.2, -0.1]; MAX_ATOMS];
    let bytes = workspace_bytes(MAX_ATOMS).unwrap();
    assert_eq!(bytes, 3 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut prepared = Direction::new(&ctx, &partition, &first, &second).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert!(finite(
        prepared.weight(0, Point::bohr(0.2, 0.3, 0.4)).unwrap()
    ));
    ctx.cancel_token().cancel();
    assert_eq!(
        prepared
            .weight(0, Point::bohr(0.2, 0.3, 0.4))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    drop(prepared);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        Direction::new(&short, &partition, &first, &second)
            .err()
            .unwrap()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new();
    let watcher = ctx.clone();
    let ctx = ctx.with_progress(Arc::new(CancelAtEntry(watcher)));
    assert_eq!(
        Direction::new(&ctx, &partition, &first, &second)
            .err()
            .unwrap()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_shapes_points_centres_seeds_and_nonfinite_output() {
    let ctx = Ctx::new();
    let mol = molecule();
    let partition = Partition::new(&mol);
    for atoms in [0, MAX_ATOMS + 1, usize::MAX] {
        assert!(workspace_bytes(atoms).is_err());
    }
    assert_eq!(
        Direction::new(&ctx, &partition, &FIRST[..2], &SECOND)
            .err()
            .unwrap()
            .code(),
        "INVALID_INPUT"
    );
    let mut seed = FIRST;
    seed[0][0] = f64::NAN;
    assert_eq!(
        Direction::new(&ctx, &partition, &seed, &SECOND)
            .err()
            .unwrap()
            .code(),
        "INVALID_INPUT"
    );
    seed[0][0] = f64::MAX;
    assert_eq!(
        Direction::new(&ctx, &partition, &seed, &seed)
            .err()
            .unwrap()
            .code(),
        "NUMERIC"
    );
    let mut prepared = Direction::new(&ctx, &partition, &FIRST, &SECOND).unwrap();
    let point = Point::bohr(0.3, 0.9, 0.4);
    for (owner, p) in [(3, point), (0, Point::bohr(f64::NAN, 0., 0.))] {
        assert_eq!(
            prepared.weight(owner, p).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        prepared
            .weight(0, Point::bohr(f64::MAX, 0., 0.))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert!(finite(prepared.weight(0, point).unwrap()));
    drop(prepared);
    for case in 0..2 {
        let mut bad = mol.clone();
        bad.atoms[0].position = if case == 0 {
            bad.atoms[1].position
        } else {
            Point::bohr(f64::NAN, 0., 0.)
        };
        assert_eq!(
            Direction::new(&ctx, &Partition::new(&bad), &FIRST, &SECOND)
                .err()
                .unwrap()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
