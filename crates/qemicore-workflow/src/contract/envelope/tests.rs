use std::fmt::Write as _;
use std::path::PathBuf;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_mol::io;

use super::super::{
    FCI, LADDER, W4, W4_HYDROGENATION, assess_mp2_term, effective_error, escalate,
    estimator_is_current, mp2_method_term, reference_rung, select, unverified_contract_term,
};
use super::*;

fn molecule(geom: &str, charge: i32, multiplicity: u32) -> Molecule {
    let format = io::Format::classify(geom).expect("format");
    io::parse(geom, format, charge, multiplicity).expect("molecule")
}

fn h2(angstrom: f64) -> Molecule {
    molecule(&format!("H 0 0 0\nH 0 0 {angstrom}\n"), 0, 1)
}

fn vendored(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(file)
}

/// Every pair's ratio, computed here from the positions and the radius table
/// and not through the code under test.
fn pair_ratios(mol: &Molecule) -> Vec<(usize, usize, f64)> {
    let radii = qemicore_mol::radii::cordero();
    let mut ratios = Vec::new();
    for i in 0..mol.len() {
        for j in 0..i {
            let sum = radii.get(mol.atoms[i].z).expect("radius")
                + radii.get(mol.atoms[j].z).expect("radius");
            let d = mol.atoms[i].position.distance(&mol.atoms[j].position);
            ratios.push((j, i, d / sum));
        }
    }
    ratios
}

/// Whether the atoms are one piece when only pairs at or below `threshold`
/// are joined: a flood fill, with no spanning tree in it.
fn connected_at(n: usize, ratios: &[(usize, usize, f64)], threshold: f64) -> bool {
    let mut reached = vec![false; n];
    let mut stack = vec![0];
    reached[0] = true;
    while let Some(at) = stack.pop() {
        for &(i, j, r) in ratios {
            let other = if i == at {
                j
            } else if j == at {
                i
            } else {
                continue;
            };
            if r <= threshold && !reached[other] {
                reached[other] = true;
                stack.push(other);
            }
        }
    }
    reached.iter().all(|r| *r)
}

/// The two numbers a spanning tree reduces to, by their definitions: the
/// smallest pair ratio, and the smallest pair ratio at which the molecule is
/// connected.
fn closest_and_bottleneck(mol: &Molecule) -> (f64, f64) {
    let ratios = pair_ratios(mol);
    let closest = ratios
        .iter()
        .map(|r| r.2)
        .min_by(f64::total_cmp)
        .expect("a pair");
    let mut thresholds: Vec<f64> = ratios.iter().map(|r| r.2).collect();
    thresholds.sort_by(f64::total_cmp);
    let bottleneck = thresholds
        .into_iter()
        .find(|t| connected_at(mol.len(), &ratios, *t))
        .expect("the complete graph is connected");
    (closest, bottleneck)
}

/// A reproducible scatter of atoms, including clusters that fall apart into
/// fragments, which is where a spanning tree's largest edge earns its name.
fn scattered(seed: u64, atoms: usize) -> Molecule {
    const ELEMENTS: [(&str, u32); 7] = [
        ("H", 1),
        ("C", 6),
        ("N", 7),
        ("O", 8),
        ("F", 9),
        ("S", 16),
        ("Cl", 17),
    ];
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    let mut geom = String::new();
    let mut electrons = 0;
    for _ in 0..atoms {
        let (symbol, z) = ELEMENTS[next() as usize % ELEMENTS.len()];
        electrons += z;
        let mut coordinate = || f64::from(next() % 6000) / 1000.0;
        let (x, y, z) = (coordinate(), coordinate(), coordinate());
        let _ = writeln!(geom, "{symbol} {x} {y} {z}");
    }
    molecule(&geom, 0, 1 + electrons % 2)
}

/// **Prim's tree has the smallest pair ratio and the connectivity threshold
/// as its two ends**, on scattered clusters of two to nine atoms. The
/// reference is the definition of each number, found by exhaustion.
#[test]
fn the_tree_ends_are_the_closest_contact_and_the_connectivity_threshold() {
    for seed in 0..60_u64 {
        let atoms = 2 + usize::try_from(seed % 8).expect("small");
        let mol = scattered(seed, atoms);
        let tree = spanning_tree(&mol).expect("tree");
        let (closest, bottleneck) = closest_and_bottleneck(&mol);
        assert_eq!(tree.edges, atoms - 1);
        assert_eq!(tree.closest.ratio.to_bits(), closest.to_bits(), "{seed}");
        assert_eq!(tree.widest.ratio.to_bits(), bottleneck.to_bits(), "{seed}");
        // The named links are real pairs of this molecule at those ratios.
        for link in [tree.closest, tree.widest] {
            let (i, j) = link.atoms;
            assert!(i < j);
            let found = pair_ratios(&mol)
                .into_iter()
                .find(|(a, b, _)| (*a, *b) == (i, j))
                .expect("pair");
            assert_eq!(found.2.to_bits(), link.ratio.to_bits());
            assert_eq!(link.z, (mol.atoms[i].z, mol.atoms[j].z));
        }
    }
}

/// The vendored file validates, is this build's, and carries both
/// populations the workflow screens against.
#[test]
fn the_vendored_envelopes_belong_to_this_build() {
    let document = document().expect("the vendored envelope file validates");
    assert_eq!(
        document.engine,
        env!("CARGO_PKG_VERSION"),
        "re-run `cargo run -p calibrate -- geometry-envelope` for this build"
    );
    assert_eq!(document.schema, SCHEMA);
    assert_eq!(document.rule, RULE);
    assert_eq!(document.radii, RADII);
    for name in [W4_11, FULL_CI] {
        let population = population(name).expect("population");
        assert!(population.ratio_min <= population.ratio_max);
        assert_eq!(
            population.ratio_min.to_bits(),
            population.closest.ratio.to_bits()
        );
        assert_eq!(
            population.ratio_max.to_bits(),
            population.widest.ratio.to_bits()
        );
        assert!(population.pairs.contains(&population.closest.pair));
        assert!(population.pairs.contains(&population.widest.pair));
    }
    let text = std::fs::read_to_string(vendored(FILE)).expect("file");
    assert_eq!(
        document.to_json().expect("json"),
        text,
        "the file is canonical"
    );
}

/// **Each envelope names the bytes it was derived from**, and those are the
/// bytes vendored now: the W4-11 set, and the full-CI calibration the fitted
/// pairs were held to — which this slice reads and does not rewrite.
#[test]
fn each_envelope_names_the_vendored_bytes_it_came_from() {
    for name in [W4_11, FULL_CI] {
        let population = population(name).expect("population");
        let bytes = std::fs::read(vendored(&population.source_file)).expect("source");
        assert_eq!(
            blake3::hash(&bytes).to_hex().to_string(),
            population.source_blake3,
            "{name}: {} changed since its envelope was derived",
            population.source_file
        );
    }
}

/// **The full-CI envelope is the range of its listed geometries and they are
/// the fitted systems.** The range is recomputed from the definitions, pair
/// by pair, and the names are held to the calibration the term is read from.
#[test]
fn the_full_ci_envelope_is_the_range_of_the_fitted_systems() {
    let population = population(FULL_CI).expect("population");
    let mut fitted: Vec<String> = Vec::new();
    let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
    let (mut molecules, mut monatomic) = (0, 0);
    for geometry in &population.geometries {
        for basis in &geometry.bases {
            fitted.push(format!("{}/{basis}", geometry.name));
        }
        let mol = io::parse(
            &geometry.xyz,
            io::Format::Xyz,
            geometry.charge,
            geometry.multiplicity,
        )
        .expect("geometry");
        if mol.len() < 2 {
            monatomic += 1;
            continue;
        }
        molecules += 1;
        let (closest, bottleneck) = closest_and_bottleneck(&mol);
        lo = lo.min(closest);
        hi = hi.max(bottleneck);
    }
    assert_eq!(population.ratio_min.to_bits(), lo.to_bits());
    assert_eq!(population.ratio_max.to_bits(), hi.to_bits());
    assert_eq!(
        (population.molecules, population.monatomic),
        (molecules, monatomic)
    );
    let mut reactions = FCI.reactions.clone();
    reactions.sort();
    fitted.sort();
    assert_eq!(fitted, reactions, "the envelope's systems are the fit's");
    assert_eq!(
        FCI.model("MP2", "any").expect("model").residuals.len(),
        fitted.len()
    );
}

/// **The W4-11 range is the hydrogenation fit's range too.** The envelope is
/// over all of the set's molecules; the term the contract composes is fitted
/// on hydrogenation energies of most of them, the beryllium species and the
/// hydrides themselves having no such reaction. Both species that set the
/// range are reactants of that fit, so a subset holding them has the same
/// range, and outside one is outside the other. Every molecule is behind an
/// atomization energy, which is the other model the set carries.
#[test]
fn the_w4_range_is_set_by_members_of_the_hydrogenation_fit() {
    let population = population(W4_11).expect("population");
    let reactants: Vec<&str> = W4_HYDROGENATION
        .reactions
        .iter()
        .filter_map(|label| label.split_once(": "))
        .filter_map(|(_, reaction)| reaction.split_whitespace().next())
        .collect();
    assert_eq!(reactants.len(), W4_HYDROGENATION.reactions.len());
    assert!(reactants.len() < population.molecules);
    for end in [&population.closest, &population.widest] {
        assert!(
            reactants.contains(&end.species.as_str()),
            "{} sets the range and is not in the hydrogenation fit",
            end.species
        );
        assert!(
            W4.reactions
                .iter()
                .any(|label| label.split_whitespace().any(|name| name == end.species)),
            "{} is behind no atomization energy",
            end.species
        );
    }
    assert_eq!(W4.reactions.len(), population.molecules);
}

/// **What cannot be compared is reported as not screened, and is never a
/// pass**: no geometry, one atom, an element the radius table lacks, more
/// atoms than the ceiling, a population with no envelope.
#[test]
fn what_cannot_be_compared_is_reported_as_not_screened() {
    let helium = molecule("He 0 0 0\n", 0, 1);
    // The covalent table reaches radon with the element table; an atom
    // past it is built directly, since no symbol names it.
    let mut unmeasured = molecule("Kr 0 0 0\nH 0 0 1.6\n", 0, 2);
    unmeasured.atoms[0].z = 87;
    unmeasured.charge = 1;
    let mut chain = String::new();
    for k in 0..=MAX_ATOMS {
        let _ = writeln!(chain, "H 0 0 {k}");
    }
    let chain = molecule(&chain, 0, 2);
    assert_eq!(chain.len(), MAX_ATOMS + 1);
    for (assessment, why) in [
        (
            assess(W4_11, None, THIS_GEOMETRY),
            "no geometry was supplied",
        ),
        (assess(W4_11, Some(&helium), THIS_GEOMETRY), "a single atom"),
        (
            assess(FULL_CI, Some(&unmeasured), THIS_GEOMETRY),
            "no covalent radius for Z=87",
        ),
        (
            assess(W4_11, Some(&chain), THIS_GEOMETRY),
            "exceed the screen's ceiling",
        ),
        (
            assess("no such set", Some(&helium), THIS_GEOMETRY),
            "no valid envelope",
        ),
    ] {
        assert_eq!(assessment.verdict, Verdict::NotScreened, "{why}");
        assert!(assessment.tree.is_none());
        assert!(assessment.reason.contains(why), "{}", assessment.reason);
        assert!(
            assessment
                .reason
                .starts_with("bonded-distance screen not applied"),
            "{}",
            assessment.reason
        );
        let mut term = mp2_method_term(0.1).expect("term");
        let before = term.calibration.clone().expect("record");
        assessment.apply(&mut term);
        let after = term.calibration.expect("record");
        assert_eq!(
            after.status, before.status,
            "not screened changes no status"
        );
        assert_eq!(after.reasons.len(), before.reasons.len() + 1);
    }
    assert_eq!(spanning_tree(&helium), Err(Unscreened::Monatomic));
    assert_eq!(spanning_tree(&unmeasured), Err(Unscreened::NoRadius(87)));
    assert_eq!(
        spanning_tree(&chain),
        Err(Unscreened::TooLarge(MAX_ATOMS + 1))
    );
}

/// **The screen demotes and never promotes.** Inside leaves `unverified`
/// unverified and `out_of_domain` out of domain; outside makes either
/// `out_of_domain` and names the pair, its separation and its ratio — which
/// is checked here against the separation written into the geometry.
#[test]
fn the_screen_demotes_and_never_promotes() {
    let envelope = population(FULL_CI).expect("population");
    let near = assess(FULL_CI, Some(&h2(0.74)), THIS_GEOMETRY);
    assert_eq!(near.verdict, Verdict::Inside);
    assert!(
        near.reason.contains("necessary condition"),
        "{}",
        near.reason
    );
    assert!(near.reason.contains("does not validate"), "{}", near.reason);

    let far = assess(FULL_CI, Some(&h2(2.5)), THIS_GEOMETRY);
    assert_eq!(far.verdict, Verdict::Outside);
    let radius = Length::bohr(qemicore_mol::radii::cordero().get(1).expect("H")).as_angstrom();
    let link = far.tree.as_ref().expect("tree").widest;
    assert!(
        (link.ratio - 2.5 / (2.0 * radius)).abs() < 1e-12,
        "{link:?}"
    );
    assert!(link.ratio > envelope.ratio_max);
    for part in [
        "atoms 1 (H) and 2 (H)",
        "2.500000 Å",
        "above the measured range",
    ] {
        assert!(far.reason.contains(part), "{part}: {}", far.reason);
    }
    let close = assess(FULL_CI, Some(&h2(0.4)), THIS_GEOMETRY);
    assert_eq!(close.verdict, Verdict::Outside);
    assert!(
        close.reason.contains("below the measured range"),
        "{}",
        close.reason
    );

    for start in [
        CalibrationStatus::Unverified,
        CalibrationStatus::OutOfDomain,
    ] {
        for (assessment, expected) in [(&near, start), (&far, CalibrationStatus::OutOfDomain)] {
            let mut term = mp2_method_term(0.1).expect("term");
            let width = (term.minus, term.plus);
            term.calibration.as_mut().expect("record").status = start;
            assessment.apply(&mut term);
            assert_eq!(term.calibration.as_ref().expect("record").status, expected);
            assert_eq!(term.basis, ConfidenceBasis::Heuristic);
            assert_eq!(term.coverage, None);
            assert_eq!((term.minus, term.plus), width, "the width is not touched");
        }
    }
}

/// **One edge outside is enough, at either end.** On scattered clusters the
/// closest contact and the connectivity threshold are found by exhaustion,
/// and the envelope is moved around them: a range that holds both is inside,
/// a range that starts above the closest contact is outside from below and
/// only from below, one that stops short of the threshold is outside from
/// above and only from above, and one strictly between them is outside at
/// both ends. A screen that asked for *every* edge to be outside, or that
/// compared the closest contact with the upper end, would call three of
/// these four inside.
#[test]
fn any_edge_outside_the_range_is_outside() {
    let template = population(FULL_CI).expect("population");
    let ranged = |lo: f64, hi: f64| {
        let mut envelope = template.clone();
        (envelope.ratio_min, envelope.ratio_max) = (lo, hi);
        envelope
    };
    let mut clusters = 0;
    for seed in 0..60_u64 {
        let atoms = 3 + usize::try_from(seed % 7).expect("small");
        let mol = scattered(seed, atoms);
        let (closest, bottleneck) = closest_and_bottleneck(&mol);
        // Clusters whose two ends are far enough apart to put a range between.
        if bottleneck < closest * 1.01 {
            continue;
        }
        clusters += 1;
        let third = (bottleneck - closest) / 3.0;
        let (low, high) = (closest + third, bottleneck - third);
        let screen =
            |lo: f64, hi: f64| assess_against("a test range", &ranged(lo, hi), &mol, THIS_GEOMETRY);
        let short = format!("{closest:.6} of their covalent-radius sum, below the measured range");
        let long = format!("{bottleneck:.6} of their covalent-radius sum, above");

        for (lo, hi) in [(closest, bottleneck), (closest / 2.0, bottleneck * 2.0)] {
            let inside = screen(lo, hi);
            assert_eq!(inside.verdict, Verdict::Inside, "{seed}: {}", inside.reason);
        }

        let below = screen(low, bottleneck);
        assert_eq!(below.verdict, Verdict::Outside, "{seed}: {}", below.reason);
        assert!(below.reason.contains(&short), "{seed}: {}", below.reason);
        assert!(!below.reason.contains("above"), "{seed}: {}", below.reason);

        let above = screen(closest, high);
        assert_eq!(above.verdict, Verdict::Outside, "{seed}: {}", above.reason);
        assert!(
            above.reason.contains(&format!("{long} the measured range")),
            "{seed}: {}",
            above.reason
        );
        assert!(!above.reason.contains("below"), "{seed}: {}", above.reason);

        let both = screen(low, high);
        assert_eq!(both.verdict, Verdict::Outside, "{seed}: {}", both.reason);
        assert!(both.reason.contains(&short), "{seed}: {}", both.reason);
        assert!(
            both.reason.contains("; and atoms ")
                && both.reason.contains(&format!("{long} that range")),
            "{seed}: {}",
            both.reason
        );
        for assessment in [&below, &above, &both] {
            assert!(
                assessment.reason.contains(OUTSIDE),
                "{seed}: {}",
                assessment.reason
            );
        }
    }
    assert!(clusters >= 40, "{clusters} clusters had two distinct ends");
}

/// **The same rule on the vendored range, with the pair named.** Linear H3+
/// against the full-CI envelope, one bond at a time: the ratios expected are
/// the separations written into the geometry over twice the tabulated
/// hydrogen radius. A stretched bond beside an ordinary one is outside from
/// above and names the stretched pair; a compressed one beside an ordinary
/// one is outside from below and names the compressed pair; one of each is
/// reported at both ends, lower first.
#[test]
fn a_tree_with_one_edge_outside_names_that_edge() {
    let envelope = population(FULL_CI).expect("population");
    let (lo, hi) = (envelope.ratio_min, envelope.ratio_max);
    let diameter =
        2.0 * Length::bohr(qemicore_mol::radii::cordero().get(1).expect("H")).as_angstrom();
    let (ordinary, short, long) = (0.74 / diameter, 0.4 / diameter, 2.5 / diameter);
    assert!(lo < ordinary && ordinary < hi);
    assert!(short < lo && hi < long);
    let chain = |second: f64, third: f64| {
        let mol = molecule(&format!("H 0 0 0\nH 0 0 {second}\nH 0 0 {third}\n"), 1, 1);
        assess(FULL_CI, Some(&mol), THIS_GEOMETRY)
    };

    let stretched = chain(0.74, 3.24);
    assert_eq!(stretched.verdict, Verdict::Outside, "{}", stretched.reason);
    let tree = stretched.tree.as_ref().expect("tree");
    assert!((tree.closest.ratio - ordinary).abs() < 1e-12, "{tree:?}");
    assert!((tree.widest.ratio - long).abs() < 1e-12, "{tree:?}");
    assert_eq!(tree.widest.atoms, (1, 2));
    for part in [
        "atoms 2 (H) and 3 (H)",
        "2.500000 Å",
        "above the measured range",
    ] {
        assert!(
            stretched.reason.contains(part),
            "{part}: {}",
            stretched.reason
        );
    }
    assert!(!stretched.reason.contains("below"), "{}", stretched.reason);

    let compressed = chain(0.4, 1.14);
    assert_eq!(
        compressed.verdict,
        Verdict::Outside,
        "{}",
        compressed.reason
    );
    let tree = compressed.tree.as_ref().expect("tree");
    assert!((tree.closest.ratio - short).abs() < 1e-12, "{tree:?}");
    assert!((tree.widest.ratio - ordinary).abs() < 1e-12, "{tree:?}");
    assert_eq!(tree.closest.atoms, (0, 1));
    for part in [
        "atoms 1 (H) and 2 (H)",
        "0.400000 Å",
        "below the measured range",
    ] {
        assert!(
            compressed.reason.contains(part),
            "{part}: {}",
            compressed.reason
        );
    }
    assert!(
        !compressed.reason.contains("above"),
        "{}",
        compressed.reason
    );

    let both = chain(0.4, 2.9);
    assert_eq!(both.verdict, Verdict::Outside, "{}", both.reason);
    let (lower, upper) = both
        .reason
        .split_once("; and ")
        .expect("both ends are reported");
    for part in ["atoms 1 (H) and 2 (H)", "below the measured range"] {
        assert!(lower.contains(part), "{part}: {}", both.reason);
    }
    for part in ["atoms 2 (H) and 3 (H)", "2.500000 Å", "above that range"] {
        assert!(upper.contains(part), "{part}: {}", both.reason);
    }
    for (clause, margin) in [
        (
            lower,
            format!("by {:.1e} of its lower end", (lo - short) / lo),
        ),
        (
            upper,
            format!("by {:.1e} of its upper end", (long - hi) / hi),
        ),
    ] {
        assert!(clause.contains(&margin), "{margin}: {}", both.reason);
    }

    // Any of the three demotes a term; none of them touches its width.
    for assessment in [&stretched, &compressed, &both] {
        let mut term = mp2_method_term(0.1).expect("term");
        let width = (term.minus, term.plus);
        assessment.apply(&mut term);
        assert_eq!(
            term.calibration.as_ref().expect("record").status,
            CalibrationStatus::OutOfDomain
        );
        assert_eq!((term.minus, term.plus), width);
    }
}

/// **A member of a population is inside its own envelope however it is
/// placed.** The fitted systems, rotated about two axes and moved, have their
/// ratios changed in the last bits; the round-off slack is what keeps the
/// two that set the range inside, and it is far too small to admit anything
/// else — a bond stretched by one part in a million is still outside.
#[test]
fn a_member_stays_inside_its_envelope_when_rotated() {
    let envelope = population(FULL_CI).expect("population");
    let (sin, cos) = 0.7_f64.sin_cos();
    for geometry in &envelope.geometries {
        let mol = io::parse(
            &geometry.xyz,
            io::Format::Xyz,
            geometry.charge,
            geometry.multiplicity,
        )
        .expect("geometry");
        if mol.len() < 2 {
            continue;
        }
        let mut moved = String::new();
        for atom in &mol.atoms {
            let p = atom.position;
            let to_angstrom = |bohr: f64| Length::bohr(bohr).as_angstrom();
            let (x, y, z) = (to_angstrom(p.x), to_angstrom(p.y), to_angstrom(p.z));
            let (x, y) = (cos * x - sin * y, sin * x + cos * y);
            let (y, z) = (cos * y - sin * z, sin * y + cos * z);
            let symbol = qemicore_mol::element::symbol(atom.z).expect("symbol");
            let _ = writeln!(moved, "{symbol} {} {} {}", x + 3.1, y - 1.7, z + 0.3);
        }
        let moved = molecule(&moved, geometry.charge, geometry.multiplicity);
        let assessment = assess(FULL_CI, Some(&moved), THIS_GEOMETRY);
        assert_eq!(assessment.verdict, Verdict::Inside, "{}", geometry.name);
    }
    let widest = &envelope.widest;
    let stretched = widest.distance_angstrom * (1.0 + 1e-6);
    assert_eq!(widest.pair, "H-H");
    assert_eq!(
        assess(FULL_CI, Some(&h2(stretched)), THIS_GEOMETRY).verdict,
        Verdict::Outside
    );
    // The lower end has the same slack and no more: the bond that sets it,
    // shortened by a part in a million, is outside as well.
    let closest = &envelope.closest;
    assert_eq!(closest.pair, "H-Li");
    let lih = |angstrom: f64| molecule(&format!("Li 0 0 0\nH 0 0 {angstrom}\n"), 0, 1);
    assert_eq!(
        assess(
            FULL_CI,
            Some(&lih(closest.distance_angstrom)),
            THIS_GEOMETRY
        )
        .verdict,
        Verdict::Inside
    );
    assert_eq!(
        assess(
            FULL_CI,
            Some(&lih(closest.distance_angstrom * (1.0 - 1e-6))),
            THIS_GEOMETRY
        )
        .verdict,
        Verdict::Outside
    );
}

/// **MP2's term carries the screen, and a stored one without it is stale.**
/// The freshness guard the store calls rejects the same term with the
/// screen's record removed, which is what a document from before this screen
/// looks like.
#[test]
fn an_mp2_term_without_the_screen_is_not_current() {
    let ctx = Ctx::new();
    let correlation = -0.02;
    for (angstrom, status) in [
        (0.74, CalibrationStatus::Unverified),
        (2.5, CalibrationStatus::OutOfDomain),
    ] {
        let mol = h2(angstrom);
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let term = assess_mp2_term(mp2_method_term(correlation).expect("term"), &mol, &basis);
        let info = term.calibration.as_ref().expect("record");
        assert_eq!(info.status, status, "{angstrom}");
        assert!(info.reasons.iter().any(|r| r.contains("single-reference")));
        assert!(estimator_is_current(&ctx, &term, Some(correlation)));

        let mut older = term.clone();
        let reasons = &mut older.calibration.as_mut().expect("record").reasons;
        reasons.retain(|r| !r.starts_with("bonded-distance screen"));
        assert_eq!(reasons.len() + 1, info.reasons.len());
        assert!(!estimator_is_current(&ctx, &older, Some(correlation)));

        // A record under another rule, another radius table or another range
        // is another build's screen, and is not served as this one's either.
        let envelope = population(FULL_CI).expect("population");
        let range = format!(
            "the measured range {:.6} to {:.6}",
            envelope.ratio_min, envelope.ratio_max
        );
        assert!(is_recorded(&term));
        for (from, to) in [
            ("mst-covalent-ratio/1", "mst-covalent-ratio/0"),
            ("cordero-2008 radii", "some-other radii"),
            (range.as_str(), "the measured range 1.000000 to 1.400000"),
        ] {
            let mut other = term.clone();
            let screen = other
                .calibration
                .as_mut()
                .expect("record")
                .reasons
                .iter_mut()
                .find(|r| r.starts_with("bonded-distance screen"))
                .expect("the screen's record");
            assert!(screen.contains(from), "{from}: {screen}");
            *screen = screen.replacen(from, to, 1);
            assert!(!is_recorded(&other), "{from}");
            assert!(
                !estimator_is_current(&ctx, &other, Some(correlation)),
                "{from}"
            );
        }
    }

    // An atom has nothing to screen, its record says so, and that is current.
    // A record that the build had no envelope is not this build's, which has.
    let helium = molecule("He 0 0 0\n", 0, 1);
    let basis = BasisSet::build("6-31G", &helium).expect("basis");
    let term = assess_mp2_term(mp2_method_term(correlation).expect("term"), &helium, &basis);
    assert!(estimator_is_current(&ctx, &term, Some(correlation)));
    let mut other = term.clone();
    let screen = other
        .calibration
        .as_mut()
        .expect("record")
        .reasons
        .iter_mut()
        .find(|r| r.starts_with("bonded-distance screen not applied"))
        .expect("the screen's record");
    let single = "a single atom has no bonded distance";
    assert!(screen.contains(single), "{screen}");
    *screen = screen.replacen(
        single,
        "this build vendors no valid envelope for the population",
        1,
    );
    assert!(!estimator_is_current(&ctx, &other, Some(correlation)));
}

/// **A record and a status that disagree are not one term this build wrote.**
/// The stretched bond's record says out of domain; with the status alone put
/// back to unverified the document is recomputed, not served. The other way
/// round is no contradiction, and a stale record is not excused by a current
/// one beside it.
#[test]
fn a_record_and_a_status_that_disagree_are_not_current() {
    let ctx = Ctx::new();
    let correlation = -0.02;
    let mol = h2(2.5);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = assess_mp2_term(mp2_method_term(correlation).expect("term"), &mol, &basis);
    assert!(is_recorded(&term));
    let mut flipped = term.clone();
    let info = flipped.calibration.as_mut().expect("record");
    assert_eq!(info.status, CalibrationStatus::OutOfDomain);
    assert!(
        info.reasons
            .iter()
            .any(|r| r.contains("the term is out of domain for this geometry"))
    );
    info.status = CalibrationStatus::Unverified;
    assert_eq!(
        flipped.calibration.as_ref().map(|i| &i.reasons),
        term.calibration.as_ref().map(|i| &i.reasons)
    );
    assert!(!is_recorded(&flipped));
    assert!(!estimator_is_current(&ctx, &flipped, Some(correlation)));
    // The other way round is no contradiction: a pass on bonded distances
    // beside a status another screen lowered is what equilibrium H2 carries
    // in a basis the fit did not measure it in.
    let mol = h2(0.74);
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let lowered = assess_mp2_term(mp2_method_term(correlation).expect("term"), &mol, &basis);
    let info = lowered.calibration.as_ref().expect("record");
    assert_eq!(info.status, CalibrationStatus::OutOfDomain);
    assert!(
        info.reasons
            .iter()
            .any(|r| r.starts_with("bonded-distance screen") && r.contains("lie in")),
        "{:?}",
        info.reasons
    );
    assert!(is_recorded(&lowered));
    assert!(estimator_is_current(&ctx, &lowered, Some(correlation)));
    // A stale record is not excused by a current one beside it.
    let mut doubled = term.clone();
    let reasons = &mut doubled.calibration.as_mut().expect("record").reasons;
    let screen = reasons
        .iter()
        .find(|r| r.starts_with("bonded-distance screen"))
        .expect("the screen's record")
        .replacen("mst-covalent-ratio/1", "mst-covalent-ratio/0", 1);
    reasons.push(screen);
    assert!(!is_recorded(&doubled));
}

/// **A reason never contradicts its own verdict.** H2 at 0.8701 Å is past
/// the widest fitted bond by a part in six thousand; at three decimals its
/// ratio and the range's end print alike, and the sentence "1.403, above the
/// range ... to 1.403" explains nothing. The ratio expected here is the
/// separation over twice the tabulated hydrogen radius, taken in Ångström.
/// However little a geometry is outside by, the reason says by how much.
#[test]
fn an_outside_reason_shows_the_ratio_past_the_end_it_crossed() {
    let envelope = population(FULL_CI).expect("population");
    let radius =
        |z: u32| Length::bohr(qemicore_mol::radii::cordero().get(z).expect("radius")).as_angstrom();
    let (lo, hi) = (envelope.ratio_min, envelope.ratio_max);
    let range = format!("the measured range {lo:.6} to {hi:.6}");

    let ratio = 0.8701 / (2.0 * radius(1));
    assert_eq!(
        format!("{ratio:.3}"),
        format!("{hi:.3}"),
        "the case at issue"
    );
    let above = assess(FULL_CI, Some(&h2(0.8701)), THIS_GEOMETRY);
    assert_eq!(above.verdict, Verdict::Outside);
    let quoted = format!("{ratio:.6}");
    assert_ne!(quoted, format!("{hi:.6}"));
    for part in [
        "0.870100 Å apart".to_owned(),
        format!("{quoted} of their covalent-radius sum, above {range}"),
        format!("by {:.1e} of its upper end", (ratio - hi) / hi),
    ] {
        assert!(above.reason.contains(&part), "{part}: {}", above.reason);
    }

    // The fitted LiH bond is the lower end, so the experimental one is below.
    let lih = molecule("Li 0 0 0\nH 0 0 1.5957\n", 0, 1);
    let ratio = 1.5957 / (radius(3) + radius(1));
    let below = assess(FULL_CI, Some(&lih), THIS_GEOMETRY);
    assert_eq!(below.verdict, Verdict::Outside);
    for part in [
        "atoms 1 (Li) and 2 (H) are 1.595700 Å apart".to_owned(),
        format!("{ratio:.6} of their covalent-radius sum, below {range}"),
        format!("by {:.1e} of its lower end", (lo - ratio) / lo),
    ] {
        assert!(below.reason.contains(&part), "{part}: {}", below.reason);
    }

    // Outside by less than the six decimals show: the amount is still given.
    let barely = envelope.widest.distance_angstrom * (1.0 + 1e-7);
    let outside = assess(FULL_CI, Some(&h2(barely)), THIS_GEOMETRY);
    assert_eq!(outside.verdict, Verdict::Outside);
    assert!(
        outside.reason.contains("by 1.0e-7 of its upper end"),
        "{}",
        outside.reason
    );
    // And at the other end: the fitted LiH bond, a part in ten million short.
    assert_eq!(envelope.closest.pair, "H-Li");
    let barely = envelope.closest.distance_angstrom * (1.0 - 1e-7);
    let lih = molecule(&format!("Li 0 0 0\nH 0 0 {barely}\n"), 0, 1);
    let outside = assess(FULL_CI, Some(&lih), THIS_GEOMETRY);
    assert_eq!(outside.verdict, Verdict::Outside);
    assert!(
        outside.reason.contains("by 1.0e-7 of its lower end"),
        "{}",
        outside.reason
    );
    assert!(!outside.reason.contains("above"), "{}", outside.reason);
}

/// **An element pair no population molecule bonds is named, and a pair one
/// does bond is not.** The full-CI molecules bond hydrogen to hydrogen,
/// helium, lithium and beryllium and nothing else, as their geometries show;
/// water's O–H edges are therefore compared with a range no O–H bond set, and
/// the reason says so. W4-11 has O–H bonds, and the heavier element written
/// first in a geometry is the same pair.
#[test]
fn an_element_pair_the_population_does_not_bond_is_named() {
    let water = molecule("O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0, 1);
    let pooled = "so only the pooled range was applied there";
    let unseen = assess(FULL_CI, Some(&water), THIS_GEOMETRY);
    assert!(
        unseen.reason.contains(
            "no molecule of the population has an edge between H-O, so only the pooled range"
        ),
        "{}",
        unseen.reason
    );
    assert_eq!(unseen.reason.matches(pooled).count(), 1);

    let seen = [
        assess(FULL_CI, Some(&h2(0.74)), THIS_GEOMETRY),
        assess(
            FULL_CI,
            Some(&molecule("He 0 0 0\nH 0 0 0.77\n", 1, 1)),
            THIS_GEOMETRY,
        ),
        assess(
            FULL_CI,
            Some(&molecule("Li 0 0 0\nH 0 0 1.6\n", 0, 1)),
            THIS_GEOMETRY,
        ),
        assess(
            FULL_CI,
            Some(&molecule("H 0 0 0\nBe 0 0 1.31\n", 1, 1)),
            THIS_GEOMETRY,
        ),
        assess(W4_11, Some(&water), THIS_GEOMETRY),
    ];
    for assessment in &seen {
        assert_eq!(assessment.verdict, Verdict::Inside, "{}", assessment.reason);
        assert!(!assessment.reason.contains(pooled), "{}", assessment.reason);
    }
    // Outside and unseen at once: both are said.
    let stretched = molecule("O 0 0 0\nH 0 0 3.0\n", 0, 2);
    let both = assess(FULL_CI, Some(&stretched), THIS_GEOMETRY);
    assert_eq!(both.verdict, Verdict::Outside);
    assert!(both.reason.contains("between H-O"), "{}", both.reason);
}

/// **A contract records the screen on every term it reports**: applied to
/// the W4-11 reference, stated as not applied to a level measured against
/// the ladder's own top, and carried unchanged through an escalation,
/// because the geometry is the request's and not the level's.
#[test]
fn a_contract_records_the_screen_on_every_term() {
    let cheapest = LADDER.iter().min_by_key(|r| r.cost).expect("ladder");
    let target = effective_error(cheapest) + 1e-9;
    let plain = select(target).expect("select");
    assert!(plain.geometry.is_none());
    assert_eq!(plain.applicability(), "unverified");
    let reference = plain.reference.clone().expect("reference term");

    // Without a molecule the W4-11 term says it was not screened.
    let unscreened = plain.contract_term(reference.clone());
    let info = unscreened.calibration.as_ref().expect("record");
    assert_eq!(info.status, CalibrationStatus::Unverified);
    assert!(
        info.reasons
            .iter()
            .any(|r| r.contains("without a geometry"))
    );
    // Nothing was compared, so there is no starting structure to qualify;
    // nor does MP2's own term, screened where its energy is, carry the clause.
    assert!(!info.reasons.iter().any(|r| r.contains(INPUT_ONLY)));
    assert!(
        !assess(FULL_CI, Some(&h2(0.74)), THIS_GEOMETRY)
            .reason
            .contains("starting structure")
    );

    let inside = plain.clone().screened(Some(&h2(0.74)));
    let outside = plain.clone().screened(Some(&h2(2.5)));
    assert_eq!(inside.applicability(), "unverified");
    assert!(outside.applicability().starts_with("out of domain"));
    for (selection, status) in [
        (&inside, CalibrationStatus::Unverified),
        (&outside, CalibrationStatus::OutOfDomain),
    ] {
        let term = selection.contract_term(reference.clone());
        let info = term.calibration.as_ref().expect("record");
        assert_eq!(info.reference, "W4-11");
        assert_eq!(info.status, status);
        assert!(
            info.reasons.iter().any(|r| r.contains(INPUT_GEOMETRY)),
            "a contract screens the input geometry and says so: {:?}",
            info.reasons
        );
        // Inside or outside, the record says a structure the job moves to
        // was not looked at: an optimization reports its energy elsewhere.
        assert!(
            info.reasons.iter().any(|r| r.contains(
                "is not screened, so for such a job this is a statement about the starting \
                 structure and not about the one the energy is reported at"
            )),
            "{:?}",
            info.reasons
        );
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.coverage, None);
        assert!(estimator_is_current(&Ctx::new(), &term, None));
        // A W4-11 term as an older build stored it has no record of the screen.
        let older = unverified_contract_term(reference.clone());
        assert!(!estimator_is_current(&Ctx::new(), &older, None));

        // The level is measured against the ladder's top, for which no
        // envelope is derived: said so, and never out of domain by this screen.
        let level = selection.contract_term(selection.level.clone());
        let info = level.calibration.as_ref().expect("record");
        assert_eq!(info.status, CalibrationStatus::Unverified);
        assert!(
            info.reasons
                .iter()
                .any(|r| r.contains("derives no geometry envelope")),
            "{:?}",
            info.reasons
        );
        assert!(estimator_is_current(&Ctx::new(), &level, None));
    }

    let next = escalate(&outside, 0.0, "test", &|_| 1.0).expect("a tighter level exists");
    assert_ne!(next.rung, outside.rung);
    assert_eq!(next.geometry, outside.geometry);
    assert!(next.applicability().starts_with("out of domain"));
    // The top rung is its own reference: its level term is the W4-11 one.
    let top = select(effective_error(reference_rung()) + 1e-9)
        .expect("top")
        .screened(Some(&h2(2.5)));
    let level = top.contract_term(top.level.clone());
    assert_eq!(
        level.calibration.expect("record").status,
        CalibrationStatus::OutOfDomain
    );
}

/// **A term that was not screened states its own cause.** A request whose
/// molecule could not be built reaches the resolver as no molecule, and an
/// assessment made against another population is not this term's; neither is
/// recorded as a level "chosen without a geometry", and neither demotes.
#[test]
fn an_unscreened_contract_term_states_its_own_cause() {
    let cheapest = LADDER.iter().min_by_key(|r| r.cost).expect("ladder");
    let plain = select(effective_error(cheapest) + 1e-9).expect("select");
    let reference = plain.reference.clone().expect("reference term");

    // A request whose molecule could not be built reaches the resolver as no
    // molecule, and the record says that, not that none was supplied.
    let unreadable = plain.clone().screened(None);
    assert_eq!(unreadable.applicability(), "unverified");
    let term = unreadable.contract_term(reference.clone());
    let info = term.calibration.as_ref().expect("record");
    assert_eq!(info.status, CalibrationStatus::Unverified);
    let screen = info
        .reasons
        .iter()
        .find(|r| r.starts_with("bonded-distance screen not applied"))
        .expect("the screen's record");
    assert!(
        screen.contains("the request's geometry could not be read"),
        "{screen}"
    );
    assert!(!screen.contains("was supplied"), "{screen}");
    assert!(estimator_is_current(&Ctx::new(), &term, None));

    // An assessment made against another population is not this term's: it
    // is recorded as such and demotes nothing, outside though it is.
    let foreign = assess_input(FULL_CI, Some(&h2(2.5)));
    assert_eq!(foreign.verdict, Verdict::Outside);
    let mut term = unverified_contract_term(reference.clone());
    record(Some(&foreign), &mut term);
    let info = term.calibration.as_ref().expect("record");
    assert_eq!(info.reference, "W4-11");
    assert_eq!(info.status, CalibrationStatus::Unverified);
    let screen = info
        .reasons
        .iter()
        .find(|r| r.starts_with("bonded-distance screen not applied"))
        .expect("the screen's record");
    assert!(
        screen.contains("the selection was screened against another population"),
        "{screen}"
    );
    assert!(!screen.contains("without a geometry"), "{screen}");
}

/// A file under another schema, with an empty range or with a field this
/// build does not know is refused, and a valid one round-trips exactly.
#[test]
fn a_malformed_envelope_file_is_refused() {
    let good = document().expect("document").clone();
    let text = good.to_json().expect("json");
    assert_eq!(Document::from_json(&text).expect("round trip"), good);

    let mut other_schema = good.clone();
    other_schema.schema = "geometry-envelope/0".into();
    let mut other_radii = good.clone();
    other_radii.radii = "some other table".into();
    let mut inverted = good.clone();
    let population = inverted.populations.get_mut(W4_11).expect("population");
    std::mem::swap(&mut population.ratio_min, &mut population.ratio_max);
    let mut empty = good.clone();
    empty
        .populations
        .get_mut(FULL_CI)
        .expect("population")
        .molecules = 0;
    for bad in [other_schema, other_radii, inverted, empty] {
        let error = Document::from_json(&bad.to_json().expect("json")).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("geometry_envelope"), "{error}");
    }
    let unknown = text.replacen("\"schema\"", "\"extra\": 1, \"schema\"", 1);
    assert!(Document::from_json(&unknown).is_err());
    assert!(Document::from_json("{}").is_err());
}

/// A population measured on nothing but atoms has no range, and a member the
/// radius table cannot measure refuses the whole population rather than
/// narrowing it silently.
#[test]
fn a_population_that_cannot_be_measured_is_refused() {
    let atoms = [("He".to_owned(), molecule("He 0 0 0\n", 0, 1))];
    assert!(measure(&atoms).is_err());
    // Francium: past the covalent table, which reaches radon.
    let mut unmeasured = molecule("Kr 0 0 0\nH 0 0 1.6\n", 0, 2);
    unmeasured.atoms[0].z = 87;
    unmeasured.charge = 1;
    let mixed = [("H2".to_owned(), h2(0.74)), ("FrH+".to_owned(), unmeasured)];
    let error = measure(&mixed).expect_err("refused");
    assert!(error.to_string().contains("FrH+"), "{error}");
    let measured = measure(&[("H2".to_owned(), h2(0.74)), atoms[0].clone()]).expect("measured");
    assert_eq!((measured.molecules, measured.monatomic), (1, 1));
    assert_eq!(measured.pairs, ["H-H"]);
    assert_eq!(measured.closest.species, "H2");
}
