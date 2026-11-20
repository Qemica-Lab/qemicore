//! Scalar channels obey the same ordered scatter/merge and fixed-tree contract.
use qemicore_tensor::{
    dual::{Dual, HyperDual},
    reduce::SlotAccumulator,
};
use rayon::prelude::*;

fn channels(v: HyperDual) -> [f64; 4] {
    [
        v.value.value,
        v.value.derivative,
        v.derivative.value,
        v.derivative.derivative,
    ]
}
fn scalar(c: [f64; 4]) -> HyperDual {
    Dual {
        value: Dual {
            value: c[0],
            derivative: c[1],
        },
        derivative: Dual {
            value: c[2],
            derivative: c[3],
        },
    }
}
fn input(index: usize) -> [f64; 4] {
    [
        [1e16, 1., -1e16, 0.1, -0., 7.][index % 6],
        (index % 11) as f64 / 3.,
        (index % 7) as f64 / -5.,
        (index % 19) as f64 / 13.,
    ]
}
fn reference_total(values: &[f64]) -> f64 {
    fn tree(v: &[f64]) -> f64 {
        match v.len() {
            0 => 0.,
            1 => v[0],
            n => tree(&v[..n / 2]) + tree(&v[n / 2..]),
        }
    }
    let partials: Vec<_> = values
        .chunks(1024)
        .map(|v| v.iter().fold(0., |s, &x| s + x))
        .collect();
    tree(&partials)
}

#[test]
fn empty_accumulators_have_zero_in_every_channel() {
    let mut a = SlotAccumulator::<HyperDual>::new(0);
    a.merge(&SlotAccumulator::new(0));
    assert!(a.as_slice().is_empty());
    assert_eq!(channels(a.total()).map(f64::to_bits), [0; 4]);
    let plain: SlotAccumulator = SlotAccumulator::new(0);
    assert_eq!(plain.total().to_bits(), 0_f64.to_bits());
}

#[test]
fn ordered_scatter_and_merge_preserve_first_derivatives_and_legacy_bits() {
    for n in [1, 1023, 1024, 1025, 3079] {
        let mut plain = SlotAccumulator::new(n);
        let mut actual = SlotAccumulator::<Dual>::new(n);
        let mut values = vec![0.; n];
        let mut derivatives = vec![0.; n];
        for pass in 0..3 {
            let mut part = SlotAccumulator::new(n);
            let mut plain_part = SlotAccumulator::new(n);
            for i in (0..n).rev() {
                let c = input(i + pass);
                let v = Dual {
                    value: c[0],
                    derivative: c[1],
                };
                part.add(i, v);
                part.add(i, v);
                plain_part.add(i, v.value);
                plain_part.add(i, v.value);
                values[i] += (0. + v.value) + v.value;
                derivatives[i] += (0. + v.derivative) + v.derivative;
            }
            actual.merge(&part);
            plain.merge(&plain_part);
        }
        for i in 0..n {
            assert_eq!(actual.as_slice()[i].value.to_bits(), values[i].to_bits());
            assert_eq!(
                actual.as_slice()[i].derivative.to_bits(),
                derivatives[i].to_bits()
            );
            assert_eq!(plain.as_slice()[i].to_bits(), values[i].to_bits());
        }
        assert_eq!(
            actual.total().value.to_bits(),
            reference_total(&values).to_bits()
        );
        assert_eq!(plain.total().to_bits(), reference_total(&values).to_bits());
        assert_eq!(
            actual.total().derivative.to_bits(),
            reference_total(&derivatives).to_bits()
        );
    }
}

#[test]
fn mixed_channels_survive_parallel_partial_construction_and_ordered_merge() {
    let n = 3079;
    let mut expected = vec![[0.; 4]; n];
    for group in 0..3 {
        for (i, slot) in expected.iter_mut().enumerate() {
            let c = input(i + group);
            for (s, v) in slot.iter_mut().zip(c) {
                *s += 0. + v;
            }
        }
    }
    let totals = std::array::from_fn::<_, 4, _>(|k| {
        reference_total(&expected.iter().map(|c| c[k]).collect::<Vec<_>>())
    });
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            let parts: Vec<_> = (0..3)
                .into_par_iter()
                .map(|group| {
                    let mut part = SlotAccumulator::new(n);
                    for i in (0..n).rev() {
                        part.add(i, scalar(input(i + group)));
                    }
                    part
                })
                .collect();
            let mut result = SlotAccumulator::new(n);
            for part in &parts {
                result.merge(part);
            }
            result
        });
        for (a, e) in actual.as_slice().iter().zip(&expected) {
            assert_eq!(channels(*a).map(f64::to_bits), e.map(f64::to_bits));
        }
        assert_eq!(
            channels(pool.install(|| actual.total())).map(f64::to_bits),
            totals.map(f64::to_bits)
        );
    }
}

#[test]
fn independent_slot_visitation_may_change_but_same_slot_order_may_not() {
    let mut a = SlotAccumulator::new(1031);
    let mut b = SlotAccumulator::new(1031);
    for i in 0..1031 {
        a.add(i, scalar(input(i)));
    }
    for i in (0..1031).rev() {
        b.add(i, scalar(input(i)));
    }
    assert_eq!(
        channels(a.total()).map(f64::to_bits),
        channels(b.total()).map(f64::to_bits)
    );
    let ordered = |values: [f64; 3]| {
        let mut acc = SlotAccumulator::new(1);
        for v in values {
            acc.add(0, v);
        }
        acc.total()
    };
    assert_eq!(ordered([1e16, -1e16, 1.]).to_bits(), 1_f64.to_bits());
    assert_eq!(ordered([1e16, 1., -1e16]).to_bits(), 0_f64.to_bits());
}

#[test]
fn merge_shape_and_add_index_panics_leave_prior_slots_unchanged() {
    let mut a = SlotAccumulator::new(2);
    a.add(0, scalar(input(4)));
    let before: Vec<_> = a
        .as_slice()
        .iter()
        .map(|&v| channels(v).map(f64::to_bits))
        .collect();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            a.merge(&SlotAccumulator::new(3));
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            a.add(2, scalar(input(1)));
        }))
        .is_err()
    );
    assert_eq!(
        a.as_slice()
            .iter()
            .map(|&v| channels(v).map(f64::to_bits))
            .collect::<Vec<_>>(),
        before
    );
}
