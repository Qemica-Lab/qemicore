use super::*;
use crate::{BasisSet, ecp_library};
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Molecule, Occupation, Point};

fn atom(symbol: &str) -> Atom {
    Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect(symbol)
}

fn molecule(atoms: &[(&str, f64)], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|&(s, z)| Atom::new(s, Point::bohr(0.0, 0.0, z)).expect(s))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("valid molecule")
}

fn families() -> [(&'static Entry, &'static Data); 2] {
    [(&SVP, &SVP_DATA), (&TZVP, &TZVP_DATA)]
}

fn heavy() -> Vec<u32> {
    (37..=57).chain(72..=86).collect()
}

/// Each pair's identity binds its three files, the assignment and attribution;
/// every embedded file verifies and matches the stamp pinned for it.
#[test]
fn identities_pin_every_file_and_the_assignment() {
    for (entry, data) in families() {
        assert_eq!(
            data_hash(entry, data).unwrap(),
            entry.data_hash,
            "{}",
            entry.name
        );
        let loaded = load(entry, data, true).unwrap();
        let (basis, set) = loaded.valence.as_ref().unwrap();
        assert_eq!(basis.stamp().unwrap(), data.valence_hash);
        assert_eq!(set.stamp().unwrap(), data.ecp_hash);
        assert_eq!(set.basis_hash(), data.valence_hash);
        assert_eq!(
            loaded.all_electron[0].stamp().unwrap(),
            data.all_electron_hash
        );
        assert_eq!(entry.license, "BSD-3-Clause");
        assert!(entry.citations.contains(&"doi:10.1039/b508541a"));
        assert!(entry.citations.contains(&"doi:10.1063/1.1622924"));
    }
    assert_ne!(SVP.data_hash, TZVP.data_hash);
}

/// H-La and Hf-Rn; Ce-Lu are the documented gap. The valence file and the ECP
/// set cover exactly the heavy elements, the all-electron file exactly H-Kr.
#[test]
fn coverage_is_h_to_la_and_hf_to_rn() {
    let expected: Vec<u32> = (1..=57).chain(72..=86).collect();
    for (entry, data) in families() {
        assert_eq!(entry.elements, expected.as_slice(), "{}", entry.name);
        let loaded = load(entry, data, true).unwrap();
        let (basis, set) = loaded.valence.as_ref().unwrap();
        assert_eq!(basis.covered_elements(), heavy());
        assert_eq!(set.covered_elements(), heavy());
        assert_eq!(
            loaded.all_electron[0].covered_elements(),
            (1..=36).collect::<Vec<u32>>()
        );
        assert_eq!(
            ecp_library::entry(&entry.name.to_ascii_lowercase())
                .unwrap()
                .name,
            entry.name
        );
    }
}

/// Spot checks against the BSE export (bitwise, by the vendoring cross-check)
/// and PySCF 2.13's bundled def2-svp.dat/def2-tzvp.dat, which agree on these
/// shells and potentials. Values copied from the vendored files.
#[test]
fn spot_checks_core_counts_shells_and_leading_exponents() {
    let ctx = Ctx::new();
    // (family, symbol, multiplicity, removed core, shell l sequence, leading exponent)
    let cases: [(&str, &str, u32, u32, &[u32], f64); 8] = [
        (
            "def2-SVP",
            "Rb",
            2,
            28,
            &[0, 0, 0, 0, 0, 1, 1, 1, 2, 2],
            4.668_788_507_1,
        ),
        (
            "def2-SVP",
            "I",
            2,
            28,
            &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
            445.904_891_76,
        ),
        (
            "def2-SVP",
            "Au",
            2,
            60,
            &[0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3],
            20.115_299,
        ),
        (
            "def2-SVP",
            "Rn",
            1,
            60,
            &[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3],
            5_187.744_246_8,
        ),
        (
            "def2-TZVP",
            "I",
            2,
            28,
            &[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3],
            5_899.579_153_3,
        ),
        (
            "def2-TZVP",
            "Xe",
            1,
            28,
            &[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3],
            6_420.248_165_6,
        ),
        (
            "def2-TZVP",
            "Au",
            2,
            60,
            &[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3],
            30.0,
        ),
        ("def2-TZVP", "Cs", 2, 46, &[], 0.0),
    ];
    for (family, symbol, multiplicity, core, ls, leading) in cases {
        let mol = Molecule::new(vec![atom(symbol)], 0, multiplicity).unwrap();
        let pair = ecp_library::build(&ctx, family, &mol).unwrap();
        assert_eq!(pair.removed_core_electrons(), core, "{family} {symbol}");
        let potential = &pair.potentials()[0];
        assert_eq!(potential.local().core_electrons(), core);
        assert_eq!(potential.local().effective_charge(), mol.atoms[0].z - core);
        // Local f, and s/p/d delta-from-local channels.
        let channels: Vec<u32> = potential
            .channels()
            .iter()
            .map(crate::ecp::ProjectorChannel::l)
            .collect();
        assert_eq!(channels, [0, 1, 2], "{family} {symbol}");
        assert!(
            pair.basis().shells.iter().all(|s| s.pure),
            "def2 is spherical"
        );
        assert!(
            pair.basis().name.contains("def2-ECP"),
            "{}",
            pair.basis().name
        );
        if !ls.is_empty() {
            let got: Vec<u32> = pair.basis().shells.iter().map(|s| s.l).collect();
            assert_eq!(got, ls, "{family} {symbol}");
            assert_eq!(
                pair.basis().shells[0].exponents[0].to_bits(),
                leading.to_bits(),
                "{family} {symbol}"
            );
        }
    }
}

/// Iodine's def2 ECP (Peterson et al. 2003): four local terms, d channel ten,
/// numbers as BSE (and PySCF) give them.
#[test]
fn iodine_potential_terms_are_the_published_ones() {
    let ctx = Ctx::new();
    let iodine = Molecule::new(vec![atom("I")], 0, 2).unwrap();
    let pair = ecp_library::build(&ctx, "def2-SVP", &iodine).unwrap();
    let potential = &pair.potentials()[0];
    assert_eq!(potential.local().terms().len(), 4);
    assert_eq!(potential.channels()[2].corrections().len(), 10);
    let first = potential.local().terms()[0];
    assert_eq!(first.power(), 0);
    assert_eq!(first.exponent().to_bits(), 19.458_609_f64.to_bits());
    assert_eq!(first.coefficient().to_bits(), (-21.842_04_f64).to_bits());
}

/// The two families carry one def2 ECP: the same potential for every element,
/// bound to different valence files.
#[test]
fn svp_and_tzvp_carry_the_same_potentials() {
    let a = load(&SVP, &SVP_DATA, true).unwrap();
    let b = load(&TZVP, &TZVP_DATA, true).unwrap();
    let (a_basis, a_set) = a.valence.as_ref().unwrap();
    let (b_basis, b_set) = b.valence.as_ref().unwrap();
    assert_eq!(a_set.models(), b_set.models());
    assert_ne!(a_set.basis_hash(), b_set.basis_hash());
    // Neither set binds the other's orbitals.
    assert!(a_set.verify_basis("tzvp", b_basis).is_err());
    assert!(b_set.verify_basis("svp", a_basis).is_err());
}

/// H-Kr through the pair is exactly the all-electron registry's def2, with a
/// zero-core Coulomb centre; HI shows both halves in one molecule.
#[test]
fn light_atoms_are_the_registry_basis_and_heavy_atoms_bring_their_core() {
    let ctx = Ctx::new();
    for family in ["def2-SVP", "def2-TZVP"] {
        let water = molecule(&[("O", 0.0), ("H", 1.8), ("H", -1.8)], 0, 1);
        let pair = ecp_library::build(&ctx, family, &water).unwrap();
        let registry = BasisSet::build(family, &water).unwrap();
        assert_eq!(pair.basis().shells, registry.shells, "{family}");
        assert_eq!(pair.basis().name, family);
        assert_eq!(pair.removed_core_electrons(), 0);
        assert!(
            pair.potentials()
                .iter()
                .all(|p| p.local().core_electrons() == 0
                    && p.local().terms().is_empty()
                    && p.channels().is_empty())
        );

        let hi = molecule(&[("H", 0.0), ("I", 3.04)], 0, 1);
        let pair = ecp_library::build(&ctx, family, &hi).unwrap();
        assert_eq!(pair.removed_core_electrons(), 28);
        assert_eq!(
            pair.occupation(),
            Occupation {
                alpha: 13,
                beta: 13
            }
        );
        assert_eq!(pair.molecule(), &hi);
        let hydrogen = BasisSet::build(family, &molecule(&[("H", 0.0)], 0, 2)).unwrap();
        let h_shells = hydrogen.shells.len();
        for (a, b) in pair.basis().shells[..h_shells].iter().zip(&hydrogen.shells) {
            assert_eq!(
                (a.l, a.atom, &a.exponents, &a.coefficients),
                (b.l, b.atom, &b.exponents, &b.coefficients)
            );
        }
        assert!(pair.basis().shells[h_shells..].iter().all(|s| s.atom == 1));
        // The valence basis never reaches the all-electron registry.
        assert_eq!(
            BasisSet::build(family, &hi).unwrap_err().code(),
            "UNSUPPORTED"
        );
    }
}

/// Lanthanides refuse by name with the reason, never with a substitute.
#[test]
fn lanthanides_are_refused_with_the_documented_gap() {
    let ctx = Ctx::new();
    for symbol in ["Ce", "Gd", "Lu"] {
        let mol = Molecule::new(
            vec![atom(symbol)],
            0,
            match symbol {
                "Ce" => 1,
                "Gd" => 9,
                _ => 2,
            },
        )
        .unwrap();
        let err = ecp_library::build(&ctx, "def2-TZVP", &mol).unwrap_err();
        assert_eq!(err.code(), "UNSUPPORTED");
        let text = err.to_string();
        assert!(
            text.contains("Ce-Lu") && text.contains("projectors"),
            "{text}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// The quoted allowance covers construction exactly and is released on drop.
#[test]
fn the_quoted_allowance_is_exact_and_released() {
    let mol = molecule(&[("Au", 0.0), ("H", 2.9)], 0, 1);
    for family in ["def2-SVP", "def2-TZVP"] {
        let bytes = ecp_library::workspace_bytes(&Ctx::new(), family, mol.len()).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let pair = ecp_library::build(&ctx, family, &mol).unwrap();
        assert_eq!(ctx.memory().used(), bytes);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            ecp_library::build(&short, family, &mol).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
    }
}

/// `data/ecp/manifest.toml` records every embedded file's stamp and elements.
#[test]
fn the_ecp_manifest_records_every_file() {
    let manifest =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ecp/manifest.toml");
    let text = std::fs::read_to_string(manifest).expect("manifest is readable");
    for (path, contents) in files() {
        let name = path.trim_start_matches("data/ecp/");
        let (stamp, zs) = if std::path::Path::new(path)
            .extension()
            .is_some_and(|e| e == "qecp")
        {
            let set = ecp_format::load_set_str(path, contents).unwrap();
            (set.stamp().unwrap(), set.covered_elements())
        } else {
            let file = crate::loader::load_str(path, contents).unwrap();
            (file.stamp().unwrap(), file.covered_elements())
        };
        let entry = text
            .split("\n[[file]]\n")
            .find(|e| e.contains(&format!("file          = \"{name}\"")))
            .unwrap_or_else(|| panic!("no manifest entry for {name}"));
        assert!(entry.contains(&stamp), "{name}: manifest hash");
        assert!(
            entry.contains(&format!(
                "elements      = \"{}\"",
                crate::library::show_elements(&zs)
            )),
            "{name}: manifest elements"
        );
        // The file on disk is the file compiled in.
        let disk = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path);
        assert_eq!(std::fs::read_to_string(disk).unwrap(), contents, "{name}");
    }
}
