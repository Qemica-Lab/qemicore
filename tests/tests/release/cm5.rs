//! Primary-source parameter provenance, not an external chemistry oracle.
use qemicore_common::units::Length;
use qemicore_props::cm5;
use serde_json::Value;
use std::collections::BTreeMap;

fn read(file: &str) -> String {
    std::fs::read_to_string(super::root().join("data/cm5").join(file)).unwrap()
}

fn decimal(value: &Value) -> f64 {
    let text = value.as_str().expect("source decimal string");
    assert!(text.contains('.') && !text.contains(['e', 'E', 'd', 'D']));
    let number = text.parse::<f64>().unwrap();
    assert!(number.is_finite());
    number
}

#[test]
fn primary_cm5_parameters_reproduce_every_supported_native_pair_and_radius() {
    let data: Value = serde_json::from_str(&read("parameters.json")).unwrap();
    assert_eq!(data["schema"], "qemicore.cm5-parameters/1");
    assert_eq!(
        decimal(&data["alpha_per_angstrom"]).to_bits(),
        cm5::ALPHA_PER_ANGSTROM.to_bits()
    );
    let atoms = data["atoms"].as_array().unwrap();
    assert_eq!(atoms.len(), 18);
    let mut atomic = Vec::new();
    for (index, atom) in atoms.iter().enumerate() {
        let z = u32::try_from(index + 1).unwrap();
        assert_eq!(atom["z"], z);
        atomic.push(decimal(&atom["d_atom"]));
        assert_eq!(
            Length::angstrom(decimal(&atom["covalent_radius_angstrom"]))
                .as_bohr()
                .to_bits(),
            cm5::covalent_radius(z).unwrap().to_bits()
        );
    }
    let pairs = data["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 6);
    let mut overrides = BTreeMap::new();
    for pair in pairs {
        let a = u32::try_from(pair["z_a"].as_u64().unwrap()).unwrap();
        let b = u32::try_from(pair["z_b"].as_u64().unwrap()).unwrap();
        assert!(0 < a && a < b && b <= 18);
        assert!(overrides.insert((a, b), decimal(&pair["d_pair"])).is_none());
    }
    assert_eq!(
        overrides.keys().copied().collect::<Vec<_>>(),
        [(1, 6), (1, 7), (1, 8), (6, 7), (6, 8), (7, 8)]
    );
    for a in 1..=18u32 {
        for b in 1..=18u32 {
            let expected = overrides.get(&(a, b)).copied().unwrap_or_else(|| {
                overrides.get(&(b, a)).map_or_else(
                    || atomic[a as usize - 1] - atomic[b as usize - 1],
                    |value| -value,
                )
            });
            assert_eq!(
                cm5::pair_parameter(a, b).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }
    assert!(cm5::pair_parameter(0, 1).is_err());
    assert!(cm5::pair_parameter(19, 1).is_err());
    assert!(cm5::covalent_radius(19).is_err());
}

#[test]
fn packaged_cm5_notices_preserve_primary_and_historical_attribution() {
    let manifest: Value = serde_json::from_str(&read("manifest.json")).unwrap();
    assert_eq!(manifest["schema"], "qemicore.cm5-provenance/1");
    assert_eq!(manifest["license"], "Apache-2.0");
    assert_eq!(manifest["file"], "parameters.json");
    assert_eq!(manifest["notice"], "README.md");
    assert_eq!(manifest["license_file"], "LICENSE-CM5PAC.txt");
    assert_eq!(manifest["element_range"], serde_json::json!([1, 18]));
    assert_eq!(manifest["decimal_values"], 43);
    assert_eq!(manifest["external_runtime_required"], false);
    assert_eq!(manifest["patent_clearance_claimed"], false);
    assert_eq!(manifest["source"]["program"], "CM5PAC");
    assert_eq!(manifest["source"]["version"], "2015");
    assert_eq!(manifest["source"]["member"], "cm5pac_v2015.tar/cm5pac.f");
    assert_eq!(
        manifest["source"]["archive_sha256"],
        "63728742a4956e7e0478ee43208fb8c7b29aae8b1243146206e13fe89879503f"
    );
    assert_eq!(
        manifest["source"]["member_sha256"],
        "acc2e8d461545e8b71f00fa8555ef8bb0b35680cd64a61101c29e82a3c3ef78e"
    );
    let license = read("LICENSE-CM5PAC.txt");
    let apache = std::fs::read_to_string(super::root().join("LICENSE")).unwrap();
    let normalized = |text: &str| {
        text.trim()
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(normalized(&license), normalized(&apache));
    let notice = read("README.md");
    for required in [
        "Kaining Duanmu",
        "Bo Wang",
        "Aleksandr V. Marenich",
        "Christopher J. Cramer",
        "Donald G. Truhlar",
        "Mantina",
        "CRC",
        "November 17, 2010",
        "92nd",
        "xtb",
        "tblite",
        "LGPL-3.0",
        "LICENSE-CM5PAC.txt",
        "manifest.json",
        "parameters.json",
        "not silently replaced or retroactively relicensed",
        "patent",
        "not an upstream NOTICE file",
    ] {
        assert!(notice.contains(required), "missing attribution: {required}");
    }
    let mut files: Vec<_> = std::fs::read_dir(super::root().join("data/cm5"))
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            assert!(entry.file_type().unwrap().is_file());
            entry.file_name().into_string().unwrap()
        })
        .collect();
    files.sort();
    assert_eq!(
        files,
        [
            "LICENSE-CM5PAC.txt",
            "README.md",
            "manifest.json",
            "parameters.json"
        ]
    );
}
