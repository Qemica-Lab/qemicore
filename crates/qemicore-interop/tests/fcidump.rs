//! FCIDUMP: index conventions, the eight-fold expansion, the round trip, and
//! one Hamiltonian whose spectrum is known.

mod common;

use common::{Rng, mutate};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::fcidump::{
    DUPLICATE_TOLERANCE, Fcidump, MAX_ORBITALS, SYMMETRY_TOLERANCE, run, write,
};
use qemicore_ops::jordan_wigner;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

/// H2 in the STO-3G basis at R = 1.4 bohr, in the basis of its two molecular
/// orbitals. The integrals are the four-figure values tabulated for the
/// minimal-basis H2 model in A. Szabo and N. S. Ostlund, *Modern Quantum
/// Chemistry* (Dover, 1996), chapter 3: h11 = -1.2528, h22 = -0.4756,
/// J11 = 0.6746, J12 = 0.6636, J22 = 0.6975, K12 = 0.1813 hartree. The core
/// energy is the nuclear repulsion 1/1.4.
const H2: &str = include_str!("fixtures/h2_sto3g.fcidump");

fn read(text: &str) -> Fcidump {
    run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn refusal(text: &str) -> String {
    match run(&Ctx::new(), text).expect_err(text) {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        QError::Unsupported { what, hint } => format!("{what} {}", hint.unwrap_or_default()),
        other => panic!("unexpected error {other:?}"),
    }
}

fn header(n: usize, electrons: usize, ms2: i32) -> String {
    format!(" &FCI NORB={n},NELEC={electrons},MS2={ms2},\n &END\n")
}

#[test]
fn records_land_where_the_index_conventions_say() {
    let dump = read(H2);
    assert_eq!((dump.orbitals, dump.electrons, dump.ms2), (2, 2, 0));
    assert_eq!((dump.alpha(), dump.beta()), (1, 1));
    assert_eq!(dump.orbital_symmetry, [1, 5]);
    assert_eq!(dump.state_symmetry, 1);
    assert!(dump.orbital_energies.is_none());
    assert!(dump.other_keys.is_empty());
    // Orbitals are counted from one in the file and from zero in the arrays.
    assert_eq!(dump.one_body.get(0, 0).to_bits(), (-1.2528_f64).to_bits());
    assert_eq!(dump.one_body.get(1, 1).to_bits(), (-0.4756_f64).to_bits());
    assert_eq!(dump.one_body.get(0, 1).to_bits(), 0.0_f64.to_bits());
    // Chemists' notation: `2 2 1 1` is the Coulomb integral (22|11) = J12,
    // `2 1 2 1` is the exchange integral (21|21) = K12.
    assert_eq!(dump.eri(0, 0, 0, 0).to_bits(), 0.6746_f64.to_bits());
    assert_eq!(dump.eri(1, 1, 0, 0).to_bits(), 0.6636_f64.to_bits());
    assert_eq!(dump.eri(0, 0, 1, 1).to_bits(), 0.6636_f64.to_bits());
    for [p, q, r, s] in [[1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1]] {
        assert_eq!(dump.eri(p, q, r, s).to_bits(), 0.1813_f64.to_bits());
    }
    assert_eq!(dump.eri(0, 0, 0, 1).to_bits(), 0.0_f64.to_bits());
    // The flat layout is ((p*n + q)*n + r)*n + s: (11|00) is at ((1*2 + 1)*2 + 0)*2 + 0.
    assert_eq!(dump.two_body[12].to_bits(), 0.6636_f64.to_bits());
    assert_eq!(dump.core_energy.to_bits(), (1.0_f64 / 1.4).to_bits());
}

#[test]
fn one_record_fills_all_eight_symmetry_partners_and_nothing_else() {
    let text = format!("{}0.5 4 2 3 1\n0.0 0 0 0 0\n", header(4, 2, 0));
    let dump = read(&text);
    let expected = [
        [3, 1, 2, 0],
        [1, 3, 2, 0],
        [3, 1, 0, 2],
        [1, 3, 0, 2],
        [2, 0, 3, 1],
        [0, 2, 3, 1],
        [2, 0, 1, 3],
        [0, 2, 1, 3],
    ];
    for [p, q, r, s] in expected {
        assert_eq!(dump.eri(p, q, r, s).to_bits(), 0.5_f64.to_bits());
    }
    assert_eq!(dump.two_body.iter().filter(|v| **v != 0.0).count(), 8);
}

/// The lowest eigenvalue of the Hamiltonian in the sector with one α and one
/// β electron, by the Jordan–Wigner matrix: spin orbital `2p` is α of orbital
/// `p` and `2p + 1` is β.
fn ground_state_one_alpha_one_beta(dump: &Fcidump) -> f64 {
    let operator = jordan_wigner::hamiltonian(&dump.one_body, &dump.two_body).unwrap();
    let full = operator.to_matrix().unwrap();
    let alpha_mask = 0b0101_usize;
    let sector: Vec<usize> = (0..full.rows())
        .filter(|bits| {
            (bits & alpha_mask).is_power_of_two() && (bits & !alpha_mask).is_power_of_two()
        })
        .collect();
    let mut block = Matrix::zeros(sector.len(), sector.len());
    for (a, &row) in sector.iter().enumerate() {
        for (b, &col) in sector.iter().enumerate() {
            block.set(a, b, full.get(row, col));
        }
    }
    let (values, _) = linalg::eigh(&Ctx::new(), &block).unwrap();
    values[0]
}

#[test]
fn the_h2_dump_has_the_full_ci_energy_of_minimal_basis_h2() {
    let dump = read(H2);
    let energy = ground_state_one_alpha_one_beta(&dump) + dump.core_energy;

    // Independent of the mapping: for two electrons in two orbitals of
    // different symmetry the singlet ground state mixes only the two
    // closed-shell determinants, coupled by K12, so the energy is the lower
    // root of a 2x2 matrix.
    let (h11, h22) = (-1.2528_f64, -0.4756_f64);
    let (j11, j22, k12) = (0.6746_f64, 0.6975_f64, 0.1813_f64);
    let (e1, e2) = (2.0 * h11 + j11, 2.0 * h22 + j22);
    let closed_form =
        0.5 * (e1 + e2) - (0.25 * (e1 - e2) * (e1 - e2) + k12 * k12).sqrt() + 1.0 / 1.4;
    assert!(
        (energy - closed_form).abs() < 1e-12,
        "{energy} vs {closed_form}"
    );

    // The literature values, to what four-figure integrals can give: the
    // Hartree-Fock total energy -1.1167 and the full-CI total energy
    // -1.1373 hartree (correlation energy -0.0206) of the same table.
    assert!((e1 + 1.0 / 1.4 - (-1.1167)).abs() < 1e-4);
    assert!((energy - (-1.137_283_8)).abs() < 1e-4, "{energy}");
    assert!((energy - e1 - 1.0 / 1.4 - (-0.0206)).abs() < 1e-4);
}

fn random_dump(rng: &mut Rng, n: usize) -> Fcidump {
    let value = |rng: &mut Rng| match rng.below(8) {
        0 => 0.0,
        1 => -0.0,
        2 => rng.finite(),
        _ => rng.unit(),
    };
    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..=p {
            let v = value(rng);
            one_body.set(p, q, v);
            one_body.set(q, p, v);
        }
    }
    let mut two_body = vec![0.0; n.pow(4)];
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    for p in 0..n {
        for q in 0..=p {
            for r in 0..n {
                for s in 0..=r {
                    let v = value(rng);
                    for (a, b) in [(p, q), (q, p)] {
                        for (c, d) in [(r, s), (s, r)] {
                            two_body[at(a, b, c, d)] = v;
                            two_body[at(c, d, a, b)] = v;
                        }
                    }
                }
            }
        }
    }
    Fcidump {
        orbitals: n,
        electrons: 4,
        ms2: 2,
        orbital_symmetry: (0..n)
            .map(|_| u32::try_from(rng.below(8)).unwrap() + 1)
            .collect(),
        state_symmetry: 3,
        one_body,
        two_body,
        core_energy: value(rng),
        orbital_energies: Some((0..n).map(|_| value(rng)).collect()),
        other_keys: Vec::new(),
    }
}

fn bits(dump: &Fcidump) -> Vec<u64> {
    dump.one_body
        .as_slice()
        .iter()
        .chain(&dump.two_body)
        .chain(dump.orbital_energies.iter().flatten())
        .chain(std::iter::once(&dump.core_energy))
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn write_then_read_is_the_identity_on_the_bits() {
    let mut rng = Rng::new(0xfc1d);
    for round in 0..40 {
        let mut dump = random_dump(&mut rng, 3 + round % 3);
        // An orbital-energy block that is all +0.0 is written as no records
        // and so reads back as absent; give it one value that is written.
        if let Some(energies) = &mut dump.orbital_energies {
            energies[0] = 0.25;
        }
        let text = write(&dump).unwrap();
        let back = read(&text);
        assert_eq!(back, dump);
        assert_eq!(bits(&back), bits(&dump));
        assert_eq!(write(&back).unwrap(), text);
    }
}

#[test]
fn read_then_write_then_read_is_a_fixed_point() {
    let dump = read(H2);
    let text = write(&dump).unwrap();
    assert!(
        text.starts_with(" &FCI NORB=  2,NELEC=  2,MS2=  0,\n  ORBSYM=1,5,\n  ISYM=1,\n &END\n")
    );
    // Four two-electron classes, two one-electron records and the core energy.
    assert_eq!(text.lines().count(), 4 + 4 + 2 + 1);
    let back = read(&text);
    assert_eq!(bits(&back), bits(&dump));
    assert_eq!(back, dump);
}

#[test]
fn headers_read_in_every_spelling_the_format_allows() {
    let body = "0.5 1 1 1 1\n-1.0D+00 1 1 0 0\n2.5d-1 0 0 0 0\n";
    let spellings = [
        "&FCI NORB=1,NELEC=2,MS2=0,ORBSYM=1,ISYM=1,&END\n",
        " &fci norb=1, nelec=2, ms2=0,\n  orbsym=1,\n  isym=1,\n /\n",
        "$FCI NORB = 1 , NELEC = 2\n$END\n",
        " &FCI\n NORB=1,\n NELEC=2,\n NPROP= 1 1 1,\n PROPBITLEN= 15,\n &END\n",
    ];
    for spelling in spellings {
        let dump = read(&format!("{spelling}{body}"));
        assert_eq!((dump.orbitals, dump.electrons, dump.ms2), (1, 2, 0));
        assert_eq!(dump.eri(0, 0, 0, 0).to_bits(), 0.5_f64.to_bits());
        assert_eq!(dump.one_body.get(0, 0).to_bits(), (-1.0_f64).to_bits());
        assert_eq!(dump.core_energy.to_bits(), 0.25_f64.to_bits());
    }
    // Keys this reader does not interpret are kept, not dropped.
    let kept = read(&format!("{}{body}", spellings[3]));
    assert_eq!(
        kept.other_keys,
        [
            ("NPROP".to_owned(), "1,1,1".to_owned()),
            ("PROPBITLEN".to_owned(), "15".to_owned())
        ]
    );
}

#[test]
fn orbital_energies_are_kept_when_the_file_has_them() {
    let text = format!(
        "{}-0.5782 1 0 0 0\n0.6703 2 0 0 0\n0.0 0 0 0 0\n",
        header(2, 2, 0)
    );
    let dump = read(&text);
    assert_eq!(dump.orbital_energies, Some(vec![-0.5782, 0.6703]));
}

#[test]
fn consistent_duplicates_are_read_and_inconsistent_ones_refused() {
    let same = format!(
        "{}0.3 2 1 1 1\n0.3 1 1 1 2\n0.1 2 1 0 0\n0.1 1 2 0 0\n0.0 0 0 0 0\n",
        header(2, 2, 0)
    );
    assert_eq!(read(&same).eri(0, 0, 0, 1).to_bits(), 0.3_f64.to_bits());
    let differ = format!(
        "{}0.3 2 1 1 1\n0.31 1 1 1 2\n0.0 0 0 0 0\n",
        header(2, 2, 0)
    );
    let message = refusal(&differ);
    assert!(message.starts_with("fcidump:line 4"), "{message}");
    assert!(message.contains("different value"), "{message}");
    let one_body = format!("{}0.1 2 1 0 0\n0.2 1 2 0 0\n0.0 0 0 0 0\n", header(2, 2, 0));
    assert!(refusal(&one_body).starts_with("fcidump:line 4"));

    // PySCF writes `(ij|kl)` and `(kl|ij)` from a four-fold array that is
    // symmetric only to rounding: these two records are from its water file
    // (`fixtures/pyscf/h2o_sto3g_full.fcidump`, lines 6 and 31). Rounding is
    // accepted and the first record kept; a difference of 1e-9, ten times
    // DUPLICATE_TOLERANCE, is still two numbers.
    let rounding = format!(
        "{}-0.416619875271226 1 1 2 1\n-0.4166198752712258 2 1 1 1\n0.0 0 0 0 0\n",
        header(2, 2, 0)
    );
    let dump = read(&rounding);
    for [p, q, r, s] in [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]] {
        assert_eq!(
            dump.eri(p, q, r, s).to_bits(),
            (-0.416_619_875_271_226_f64).to_bits()
        );
    }
    let beyond = format!(
        "{}-0.416619875271226 1 1 2 1\n-0.416619876271226 2 1 1 1\n0.0 0 0 0 0\n",
        header(2, 2, 0)
    );
    let gap = ("-0.416619875271226".parse::<f64>().unwrap()
        - "-0.416619876271226".parse::<f64>().unwrap())
    .abs();
    assert!(gap > DUPLICATE_TOLERANCE);
    assert!(refusal(&beyond).contains("different value"));
}

#[test]
#[allow(clippy::too_many_lines, reason = "one table of cases")]
fn malformed_files_are_refused_with_the_line() {
    let with = |records: &str| format!("{}{records}", header(2, 2, 0));
    let cases = [
        ("fcidump:line 3", "4 field", with("0.5 1 1 1\n")),
        ("fcidump:line 3", "six-field", with("0.5 0.0 1 1 1 1\n")),
        (
            "fcidump:line 4",
            "not a finite number",
            with("0.5 1 1 1 1\nNaN 2 2 1 1\n"),
        ),
        (
            "fcidump:line 3",
            "not a finite number",
            with("1e999 1 1 1 1\n"),
        ),
        ("fcidump:line 3", "not an orbital", with("0.5 3 1 1 1\n")),
        ("fcidump:line 3", "not an orbital", with("0.5 -1 1 1 1\n")),
        ("fcidump:line 3", "not an orbital", with("0.5 1.0 1 1 1\n")),
        ("fcidump:line 3", "no FCIDUMP record", with("0.5 0 1 0 0\n")),
        ("fcidump:line 3", "no FCIDUMP record", with("0.5 1 1 0 1\n")),
        ("fcidump:line 3", "no FCIDUMP record", with("0.5 0 0 1 1\n")),
        (
            "fcidump:line 4",
            "second `0 0 0 0`",
            with("0.0 0 0 0 0\n0.7 0 0 0 0\n"),
        ),
        ("fcidump", "truncated", with("0.5 1 1 1 1\n")),
        (
            "fcidump:line 1",
            "unrestricted",
            "&FCI NORB=2,NELEC=2,UHF=.TRUE.,&END\n".to_owned(),
        ),
        (
            "fcidump:line 1",
            "unrestricted",
            "&FCI NORB=2,NELEC=2,IUHF=1,&END\n".to_owned(),
        ),
        (
            "fcidump:line 1",
            "expected the namelist",
            "0.5 1 1 1 1\n".to_owned(),
        ),
        ("fcidump", "not an FCIDUMP", String::new()),
        (
            "fcidump",
            "never closed",
            "&FCI NORB=2,NELEC=2,\n".to_owned(),
        ),
        ("fcidump", "no NORB", "&FCI NELEC=2,&END\n".to_owned()),
        ("fcidump", "no NELEC", "&FCI NORB=2,&END\n".to_owned()),
        (
            "fcidump",
            "NORB is zero",
            "&FCI NORB=0,NELEC=0,&END\n".to_owned(),
        ),
        (
            "fcidump:line 1",
            "not an integer",
            "&FCI NORB=two,NELEC=2,&END\n".to_owned(),
        ),
        (
            "fcidump:line 2",
            "given twice",
            "&FCI NORB=2,\nNORB=2,NELEC=2,&END\n".to_owned(),
        ),
        (
            "fcidump",
            "does not fit",
            "&FCI NORB=2,NELEC=5,&END\n".to_owned(),
        ),
        (
            "fcidump",
            "does not fit",
            "&FCI NORB=2,NELEC=2,MS2=1,&END\n".to_owned(),
        ),
        (
            "fcidump",
            "does not fit",
            "&FCI NORB=2,NELEC=2,MS2=4,&END\n".to_owned(),
        ),
        (
            "fcidump",
            "does not fit",
            "&FCI NORB=2,NELEC=3,MS2=-3,&END\n".to_owned(),
        ),
        (
            "fcidump",
            "ORBSYM has 3",
            "&FCI NORB=2,NELEC=2,ORBSYM=1,1,1,&END\n".to_owned(),
        ),
    ];
    for (location, needle, text) in cases {
        let message = refusal(&text);
        assert!(
            message.starts_with(location),
            "{location:?} not at the head of {message:?}"
        );
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
    }
    // UHF=.FALSE. is a restricted dump and reads.
    let restricted = "&FCI NORB=1,NELEC=2,UHF=.FALSE.,&END\n0.0 0 0 0 0\n";
    assert_eq!(
        read(restricted).other_keys,
        [("UHF".to_owned(), ".FALSE.".to_owned())]
    );
}

#[test]
fn the_writer_refuses_what_it_would_have_to_discard() {
    let mut rng = Rng::new(11);
    let good = random_dump(&mut rng, 3);
    assert!(write(&good).is_ok());

    // Asymmetry under the tolerance is rounding and is written; above it,
    // the writer would be choosing one of two values.
    let mut near = good.clone();
    near.two_body[1] += SYMMETRY_TOLERANCE * 1e-3;
    let mut far = good.clone();
    far.two_body[1] = good.two_body[1] + 1.0;
    let mut skew = good.clone();
    skew.one_body.set(0, 1, good.one_body.get(0, 1) + 1.0);
    // The scale of the tolerance is the largest value, so pin it to one.
    for dump in [&mut near, &mut far, &mut skew] {
        for v in dump.two_body.iter_mut().filter(|v| v.abs() > 1.0) {
            *v = 0.0;
        }
        dump.core_energy = 0.0;
        dump.orbital_energies = None;
    }
    let symmetric_again = |dump: &Fcidump| write(dump).is_ok();
    // Zeroing large values kept the symmetry of everything but the planted entry.
    assert!(symmetric_again(&near));
    assert!(
        matches!(write(&far), Err(QError::InvalidInput { field, .. }) if field == "fcidump.two_body")
    );
    assert!(
        matches!(write(&skew), Err(QError::InvalidInput { field, .. }) if field == "fcidump.one_body")
    );

    let mut bad = good.clone();
    bad.two_body.pop();
    assert!(write(&bad).is_err());
    let mut bad = good.clone();
    bad.core_energy = f64::NAN;
    assert!(write(&bad).is_err());
    let mut bad = good.clone();
    bad.electrons = 7;
    assert!(write(&bad).is_err());
    let mut bad = good.clone();
    bad.orbital_symmetry.pop();
    assert!(write(&bad).is_err());
    let mut bad = good;
    bad.orbitals = 2;
    assert!(write(&bad).is_err());
}

#[test]
fn the_ceiling_and_the_context_are_honoured() {
    let over = format!("&FCI NORB={},NELEC=2,&END\n0.0 0 0 0 0\n", MAX_ORBITALS + 1);
    assert!(matches!(
        run(&Ctx::new(), &over),
        Err(QError::Unsupported { .. })
    ));

    // 8 orbitals need 8^4 doubles = 32 KiB; a 16 KiB budget refuses them
    // before they are allocated.
    let eight = format!("{}0.0 0 0 0 0\n", header(8, 2, 0));
    let starved = Ctx::new().with_memory_limit(16 * 1024);
    assert!(matches!(
        run(&starved, &eight),
        Err(QError::MemoryExceeded { .. })
    ));
    assert!(run(&Ctx::new().with_memory_limit(64 * 1024), &eight).is_ok());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(run(&cancelled, H2), Err(QError::Cancelled { .. })));
}

#[test]
fn mutated_dumps_return_and_never_panic() {
    let dictionary = [
        "&FCI",
        "&END",
        "/",
        "=",
        ",",
        "NORB=",
        "NELEC=",
        "MS2=",
        "ORBSYM=",
        "UHF=.TRUE.",
        "0 0 0 0",
        " 1 1 1 1",
        "\n",
        " ",
        "-",
        "1e400",
        "NaN",
        "99999999999999999999",
        "D+00",
        ".",
        "NORB=64,",
        "NORB=3,",
    ];
    let mut rng = Rng::new(0xd0_0d);
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let seeds = [H2.to_owned(), write(&random_dump(&mut rng, 3)).unwrap()];
    let (mut accepted, mut refused) = (0, 0);
    for round in 0..1500 {
        let mutated = mutate(&mut rng, &seeds[round % 2], &dictionary);
        match run(&ctx, &mutated) {
            // What is accepted is symmetric by construction, so it must write.
            Ok(dump) => {
                accepted += 1;
                let text = write(&dump).unwrap();
                let back = read(&text);
                assert_eq!(back.two_body.len(), dump.two_body.len());
            }
            Err(_) => refused += 1,
        }
    }
    assert!(
        accepted > 20 && refused > 200,
        "{accepted} accepted, {refused} refused"
    );
}
