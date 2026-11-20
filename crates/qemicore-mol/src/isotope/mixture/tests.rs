use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

#[test]
fn every_element_retains_raw_source_and_actual_mass_without_implicit_defaults() {
    let ctx = Ctx::new();
    for z in 1..=18 {
        let raw: Vec<_> = abundance::entries()
            .unwrap()
            .into_iter()
            .filter(|a| a.atomic_number == z)
            .collect();
        let mixture = run(&ctx, &[z], 4).unwrap();
        assert_eq!(mixture.isotopologues().len(), raw.len());
        assert_eq!(mixture.elements(), &[z]);
        let dist = &mixture.distributions()[0];
        let total = reduce::sum(&raw.iter().map(|a| a.percent).collect::<Vec<_>>());
        assert_eq!(dist.source_sum_percent.to_bits(), total.to_bits());
        for ((choice, member), entry) in dist.choices.iter().zip(mixture.isotopologues()).zip(raw) {
            assert_eq!(choice.abundance, entry);
            let mass = crate::isotope::lookup(z, entry.mass_number).unwrap();
            assert_eq!(choice.mass, mass);
            assert_eq!(member.mass_numbers, [entry.mass_number]);
            assert_eq!(member.masses_u[0].to_bits(), mass.mass_u.to_bits());
            assert_eq!(
                member.probability.to_bits(),
                (entry.percent / total).to_bits()
            );
            assert_eq!(choice.probability.to_bits(), member.probability.to_bits());
        }
        assert!((mixture.total_probability() - 1.0).abs() < 3e-16);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn explicit_normalization_keeps_nonunit_source_totals_and_missing_uncertainties() {
    let ctx = Ctx::new();
    for (z, total) in [(8, 99.99985_f64), (12, 100.001), (16, 99.9938)] {
        let mixture = run(&ctx, &[z], 4).unwrap();
        let dist = &mixture.distributions()[0];
        assert!((dist.source_sum_percent - total).abs() < 3e-14);
        assert_ne!(dist.source_sum_percent.to_bits(), 100.0_f64.to_bits());
        for choice in &dist.choices {
            assert_ne!(
                choice.probability.to_bits(),
                (choice.abundance.percent / 100.0).to_bits()
            );
            assert!(choice.abundance.uncertainty_percent.is_some());
        }
    }
    let mono = run(&ctx, &[4, 9, 11, 13, 15], 1).unwrap();
    assert_eq!(mono.isotopologues().len(), 1);
    assert_eq!(mono.total_probability().to_bits(), 1.0_f64.to_bits());
    assert!(
        mono.distributions()
            .iter()
            .all(|d| d.choices[0].abundance.uncertainty_percent.is_none())
    );
}

#[test]
fn ordered_hydrogen_assignments_reproduce_independent_binomial_marginals() {
    let ctx = Ctx::new();
    let mixture = run(&ctx, &[1, 1, 1], 8).unwrap();
    let expected = [
        [1, 1, 1],
        [1, 1, 2],
        [1, 2, 1],
        [1, 2, 2],
        [2, 1, 1],
        [2, 1, 2],
        [2, 2, 1],
        [2, 2, 2],
    ];
    let p = 99.9855_f64 / 100.0;
    let q = 0.0145_f64 / 100.0;
    let mut groups: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());
    for (member, numbers) in mixture.isotopologues().iter().zip(expected) {
        assert_eq!(member.mass_numbers, numbers);
        let heavy = numbers.into_iter().filter(|&a| a == 2).count();
        let reference = match heavy {
            0 => p * p * p,
            1 => p * p * q,
            2 => p * q * q,
            _ => q * q * q,
        };
        assert_eq!(member.probability.to_bits(), reference.to_bits());
        groups[heavy].push(member.probability);
    }
    for (group, expected) in
        groups
            .iter()
            .zip([p * p * p, 3.0 * p * p * q, 3.0 * p * q * q, q * q * q])
    {
        assert!((reduce::sum(group) - expected).abs() < 1e-15);
    }
    // No factor of three is attached to any one ordered assignment.
    assert_eq!(groups[1].len(), 3);
    assert!(mixture.isotopologues().last().unwrap().probability > 0.0);
}

#[test]
fn water_product_has_all_twelve_isotopologues_and_site_marginals() {
    let ctx = Ctx::new();
    let mixture = run(&ctx, &[8, 1, 1], 12).unwrap();
    assert_eq!(mixture.isotopologues().len(), 12);
    for site in 0..3 {
        let z = mixture.elements()[site];
        let dist = mixture
            .distributions()
            .iter()
            .find(|d| d.atomic_number == z)
            .unwrap();
        for choice in &dist.choices {
            let weights: Vec<_> = mixture
                .isotopologues()
                .iter()
                .filter(|m| m.mass_numbers[site] == choice.mass.mass_number)
                .map(|m| m.probability)
                .collect();
            assert!((reduce::sum(&weights) - choice.probability).abs() < 4e-16);
        }
    }
}

#[test]
fn atom_permutation_preserves_assignment_masses_and_probability_bits() {
    let ctx = Ctx::new();
    let a = run(&ctx, &[8, 1, 16, 1], 48).unwrap();
    let b = run(&ctx, &[1, 16, 8, 1], 48).unwrap();
    let permutation = [3, 2, 0, 1];
    assert_eq!(a.distributions(), b.distributions());
    for member in a.isotopologues() {
        let numbers: Vec<_> = permutation.map(|i| member.mass_numbers[i]).into();
        let other = b
            .isotopologues()
            .iter()
            .find(|m| m.mass_numbers == numbers)
            .unwrap();
        assert_eq!(other.probability.to_bits(), member.probability.to_bits());
        assert_eq!(
            other
                .masses_u
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>(),
            permutation.map(|i| member.masses_u[i].to_bits())
        );
    }
    assert!((a.total_probability() - b.total_probability()).abs() < 3e-16);
}

#[test]
fn invalid_and_work_exhausted_requests_never_return_prefix_distributions() {
    let ctx = Ctx::new();
    for (elements, limit) in [
        (&[][..], 1),
        (&[0][..], 1),
        (&[19][..], 1),
        (&[u32::MAX][..], 1),
        (&[1][..], 0),
        (&[1][..], MAX_ISOTOPOLOGUES + 1),
        (&[4; MAX_ATOMS + 1][..], 1),
    ] {
        assert_eq!(quote(elements, limit).unwrap_err().code(), "INVALID_INPUT");
        assert_eq!(
            run(&ctx, elements, limit).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for (elements, limit) in [
        (&[1][..], 1),
        (&[8, 1, 1][..], 11),
        (&[1; 17][..], MAX_ISOTOPOLOGUES),
        (&[16; MAX_ATOMS][..], MAX_ISOTOPOLOGUES),
    ] {
        assert_eq!(
            quote(elements, limit).unwrap_err().code(),
            "TARGET_UNREACHABLE"
        );
        assert_eq!(
            run(&ctx, elements, limit).unwrap_err().code(),
            "TARGET_UNREACHABLE"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let error = quote(&[8, 26], 4).unwrap_err();
    assert!(
        format!("{error}").contains("isotope data beyond Ar not vendored"),
        "{error}"
    );
    let mut invalid_late = vec![16; MAX_ATOMS];
    invalid_late[MAX_ATOMS - 1] = 0;
    assert_eq!(quote(&invalid_late, 1).unwrap_err().code(), "INVALID_INPUT");
}

#[test]
fn exact_short_occupied_and_retained_admission_match_the_quote() {
    let quote = quote(&[8, 1, 1], 12).unwrap();
    assert_eq!(quote.atoms, 3);
    assert_eq!(quote.isotopologues, 12);
    let short = Ctx::new().with_memory_limit(quote.bytes - 1);
    assert_eq!(
        run(&short, &[8, 1, 1], 12).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(quote.bytes);
    let occupied = exact.reserve_memory(1).unwrap();
    assert_eq!(
        run(&exact, &[8, 1, 1], 12).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    drop(occupied);
    let mixture = run(&exact, &[8, 1, 1], 12).unwrap();
    assert_eq!(mixture.quote(), quote);
    assert_eq!(exact.memory().used(), quote.bytes);
    assert_eq!(
        run(&exact, &[8, 1, 1], 12).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(mixture);
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn maximum_atom_and_cardinality_domains_keep_rare_members() {
    let ctx = Ctx::new();
    let mut elements = [4; MAX_ATOMS];
    elements[..16].fill(2);
    let mixture = run(&ctx, &elements, MAX_ISOTOPOLOGUES).unwrap();
    assert_eq!(mixture.isotopologues().len(), MAX_ISOTOPOLOGUES);
    let rare = &mixture.isotopologues()[0];
    assert!(rare.mass_numbers[..16].iter().all(|&a| a == 3));
    assert!(rare.probability > 0.0 && rare.probability < 1e-90);
    assert!((mixture.total_probability() - 1.0).abs() < 1e-14);
    assert_eq!(
        mixture.isotopologues().last().unwrap().mass_numbers.len(),
        MAX_ATOMS
    );
    assert_eq!(ctx.memory().used(), mixture.quote().bytes);
    drop(mixture);
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelAt {
    ctx: Ctx,
    ordinal: u64,
}
impl ProgressSink for CancelAt {
    fn emit(&self, event: &Progress) {
        if event.iteration == Some(self.ordinal) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_middle_and_final_cancellation_drop_the_complete_owned_envelope() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx, &[1], 2).unwrap_err().code(), "CANCELLED");
    for ordinal in [0, 1024, 4096] {
        let ctx = Ctx::new();
        let sink = CancelAt {
            ctx: ctx.clone(),
            ordinal,
        };
        let ctx = ctx.with_progress(Arc::new(sink));
        assert_eq!(run(&ctx, &[1; 12], 4096).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn one_two_and_eight_workers_keep_order_weights_and_mass_bits() {
    let ctx = Ctx::new();
    let reference = run(&ctx, &[1, 16, 8, 1], 48).unwrap();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| run(&Ctx::new(), &[1, 16, 8, 1], 48).unwrap()))
                .collect();
            for handle in handles {
                let actual = handle.join().unwrap();
                assert_eq!(actual.distributions(), reference.distributions());
                assert_eq!(
                    actual.total_probability().to_bits(),
                    reference.total_probability().to_bits()
                );
                assert_eq!(actual.isotopologues(), reference.isotopologues());
                for (a, b) in actual.isotopologues().iter().zip(reference.isotopologues()) {
                    assert_eq!(a.probability.to_bits(), b.probability.to_bits());
                    assert_eq!(
                        a.masses_u.iter().map(|m| m.to_bits()).collect::<Vec<_>>(),
                        b.masses_u.iter().map(|m| m.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
        });
    }
}
