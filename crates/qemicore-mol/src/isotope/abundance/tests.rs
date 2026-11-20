use super::*;

#[test]
fn every_source_value_uncertainty_and_page_matches_the_reviewed_selection() {
    let expected: [(u32, u16, f64, Option<f64>, u8); ENTRY_COUNT] = [
        (1, 1, 99.9855, Some(0.0078), 20),
        (1, 2, 0.0145, Some(0.0078), 20),
        (2, 3, 0.0002, Some(0.0002), 20),
        (2, 4, 99.9998, Some(0.0002), 20),
        (3, 6, 4.85, Some(1.71), 20),
        (3, 7, 95.15, Some(1.71), 20),
        (4, 9, 100.0, None, 21),
        (5, 10, 19.65, Some(0.44), 21),
        (5, 11, 80.35, Some(0.44), 22),
        (6, 12, 98.94, Some(0.06), 22),
        (6, 13, 1.06, Some(0.06), 22),
        (7, 14, 99.6205, Some(0.0247), 23),
        (7, 15, 0.3795, Some(0.0247), 23),
        (8, 16, 99.757, Some(0.011), 23),
        (8, 17, 0.03835, Some(0.00096), 23),
        (8, 18, 0.2045, Some(0.0102), 24),
        (9, 19, 100.0, None, 24),
        (10, 20, 90.48, Some(0.03), 24),
        (10, 21, 0.27, Some(0.01), 25),
        (10, 22, 9.25, Some(0.03), 25),
        (11, 23, 100.0, None, 26),
        (12, 24, 78.965, Some(0.049), 26),
        (12, 25, 10.011, Some(0.013), 26),
        (12, 26, 11.025, Some(0.038), 27),
        (13, 27, 100.0, None, 27),
        (14, 28, 92.2545, Some(0.0037), 28),
        (14, 29, 4.672, Some(0.016), 28),
        (14, 30, 3.0735, Some(0.0021), 28),
        (15, 31, 100.0, None, 29),
        (16, 32, 94.85, Some(2.55), 29),
        (16, 33, 0.763, Some(0.020), 30),
        (16, 34, 4.365, Some(0.235), 30),
        (16, 36, 0.0158, Some(0.0017), 31),
        (17, 35, 75.8, Some(0.2), 30),
        (17, 37, 24.2, Some(0.2), 31),
        (18, 36, 0.3336, Some(0.0210), 31),
        (18, 38, 0.0629, Some(0.0070), 32),
        (18, 40, 99.6035, Some(0.0250), 33),
    ];
    for (entry, (z, a, percent, uncertainty, page)) in entries().unwrap().into_iter().zip(expected)
    {
        assert_eq!(
            (entry.atomic_number, entry.mass_number, entry.source_page),
            (z, a, page)
        );
        assert_eq!(entry.symbol, crate::element::symbol(z).unwrap());
        assert_eq!(entry.percent.to_bits(), percent.to_bits(), "Z={z}, A={a}");
        assert_eq!(
            entry.uncertainty_percent.map(f64::to_bits),
            uncertainty.map(f64::to_bits)
        );
        assert_eq!(lookup(z, a).unwrap(), entry);
        assert_eq!(crate::isotope::lookup(z, a).unwrap().symbol, entry.symbol);
    }
}

#[test]
fn raw_percentages_are_not_silently_normalized_or_defaulted() {
    let table = entries().unwrap();
    for (z, expected) in [(8, 99.99985_f64), (12, 100.001), (16, 99.9938)] {
        let sum: f64 = table
            .iter()
            .filter(|e| e.atomic_number == z)
            .map(|e| e.percent)
            .sum();
        assert!((sum - expected).abs() < 3e-14);
        assert_ne!(sum.to_bits(), 100.0_f64.to_bits());
    }
    assert_eq!(lookup(4, 9).unwrap().uncertainty_percent, None);
    assert_eq!(
        lookup(1, 2).unwrap().percent.to_bits(),
        0.0145_f64.to_bits()
    );
    for (z, a) in [
        (0, 1),
        (1, 0),
        (1, 3),
        (6, 14),
        (18, 39),
        (19, 39),
        (u32::MAX, u16::MAX),
    ] {
        assert_eq!(lookup(z, a).unwrap_err().code(), "INVALID_INPUT");
    }
    assert!(
        format!("{}", lookup(29, 63).unwrap_err()).contains("isotope data beyond Ar not vendored")
    );
    // Mass availability does not imply a fabricated abundance.
    assert!(crate::isotope::lookup(1, 3).is_ok());
    assert!(crate::isotope::lookup(6, 14).is_ok());
}

#[test]
fn malformed_coverage_identity_pages_and_source_numbers_are_refused() {
    let mut variants = vec![
        DATA.replacen("atomic_number", "z", 1),
        DATA.replacen("1,H,1,", "1,He,1,", 1),
        DATA.replacen("1,H,1,", "0,H,1,", 1),
        DATA.replacen("1,H,1,", "01,H,1,", 1),
        DATA.replacen("1,H,1,", "1,H,+1,", 1),
        DATA.replacen("1,H,2,", "1,H,3,", 1),
        DATA.replacen("1,H,2,", "1,H,1,", 1),
        DATA.replacen("030001-20", "030001-21", 1),
        DATA.replacen("030001-20", "030001-020", 1),
        DATA.replacen("030001-20", "030003-20", 1),
        DATA.replacen("100,,", "100,0,", 1),
        DATA.replacen("100,,", "99,,", 1),
        DATA.replacen("1,H,1,", "1,H,1,extra,", 1),
        DATA.lines()
            .take(ENTRY_COUNT)
            .collect::<Vec<_>>()
            .join("\n"),
        format!("{DATA}\n"),
        format!("{DATA}{}\n", DATA.lines().nth(1).unwrap()),
    ];
    for bad in [
        "",
        "0",
        "-1",
        "+1",
        "101",
        "100",
        "NaN",
        "inf",
        "1e1",
        "1.0#",
        "01.0",
        ".5",
        "5.",
        "1.0000001",
        "99999999999999999999999",
    ] {
        variants.push(DATA.replacen("99.9855", bad, 1));
    }
    for bad in [
        "",
        "0",
        "-1",
        "+1",
        "078",
        "7.8",
        "7e1",
        "NaN",
        "1000001",
        "99999999999999999999999",
    ] {
        variants.push(DATA.replacen(",78,", &format!(",{bad},"), 1));
    }
    let mut swapped: Vec<_> = DATA.lines().collect();
    swapped.swap(1, 2);
    variants.push(swapped.join("\n"));
    for data in variants {
        assert_ne!(data, DATA);
        assert_eq!(
            parse::entries(&data).unwrap_err().code(),
            "INTERNAL",
            "{data}"
        );
    }
}

#[test]
fn one_two_and_eight_threads_preserve_all_lookup_bits_and_legacy_masses() {
    let before = (1..=18)
        .map(|z| crate::element::mass(z).unwrap().to_bits())
        .collect::<Vec<_>>();
    let bits = || {
        entries().unwrap().map(|e| {
            (
                e.atomic_number,
                e.mass_number,
                e.percent.to_bits(),
                e.uncertainty_percent.map(f64::to_bits),
                e.source_page,
            )
        })
    };
    let expected = bits();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(bits)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
    assert_eq!(
        before,
        (1..=18)
            .map(|z| crate::element::mass(z).unwrap().to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn complete_source_and_rights_notices_are_embedded() {
    // Whole-byte regression pins, not cryptographic source authentication.
    // Preparation separately verified the manifest's SHA-256 data/license hashes.
    for (text, expected) in [
        (DATA, 11_563_516_188_126_138_949_u64),
        (NOTICE, 13_299_026_068_842_569_785),
        (MANIFEST, 919_684_381_042_654_112),
        (LICENSE, 6_850_803_805_246_676_643),
    ] {
        let fingerprint = text.bytes().fold(14_695_981_039_346_656_037_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(1_099_511_628_211)
        });
        assert_eq!(fingerprint, expected);
    }
    assert!(MANIFEST.contains(DATASET));
    assert!(MANIFEST.contains("\"ordinary_mixture_jobs_connected\": false"));
    assert!(MANIFEST.contains("2de661832dd7eeb788f8e7c3716f428bd22498a320c2203fb79f7727795228ab"));
    assert!(NOTICE.contains("10.1088/1674-1137/abddae"));
    assert!(NOTICE.contains("CC BY 3.0"));
    assert_eq!(LICENSE, crate::isotope::LICENSE);
    assert!(LICENSE.len() > 19_000);
}
