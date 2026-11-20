//! Embedded, licensed reference levels. No harmonic/anharmonic equivalence.

const DATA: &str = include_str!("../../../../data/benchmarks/nacl-barton-levels.csv");
const NOTICE: &str = include_str!("../../../../data/benchmarks/NACL-BARTON.md");

#[derive(Debug, PartialEq)]
struct Level {
    id: u32,
    v: u32,
    j: u32,
    energy_cm: f64,
}

fn parse(text: &str) -> Option<Vec<Level>> {
    let mut lines = text.lines();
    if lines.next()? != "state_id,v,J,energy_cm-1" {
        return None;
    }
    let mut levels = Vec::new();
    for (v, line) in lines.enumerate() {
        let mut fields = line.split(',');
        let level = Level {
            id: fields.next()?.parse().ok()?,
            v: fields.next()?.parse().ok()?,
            j: fields.next()?.parse().ok()?,
            energy_cm: fields.next()?.parse().ok()?,
        };
        if fields.next().is_some()
            || v >= 6
            || level.v as usize != v
            || level.j != 0
            || level.id == 0
            || !level.energy_cm.is_finite()
            || (v == 0 && level.energy_cm != 0.)
            || levels.last().is_some_and(|previous: &Level| {
                previous.id >= level.id || previous.energy_cm >= level.energy_cm
            })
        {
            return None;
        }
        levels.push(level);
    }
    (levels.len() == 6).then_some(levels)
}

pub(super) fn fundamental_cm() -> f64 {
    let levels = parse(DATA).expect("checked embedded NaCl reference levels");
    levels[1].energy_cm - levels[0].energy_cm
}

#[test]
fn archived_levels_keep_units_quantum_labels_and_license() {
    let levels = parse(DATA).unwrap();
    assert_eq!(
        levels.iter().map(|level| level.id).collect::<Vec<_>>(),
        [1, 559, 1114, 1667, 2219, 2769]
    );
    assert_eq!(
        levels
            .iter()
            .map(|level| level.energy_cm)
            .collect::<Vec<_>>(),
        [
            0.,
            360.855_897,
            718.213_220,
            1_072.106_939,
            1_422.571_747,
            1_769.642_068
        ]
    );
    let gaps: Vec<_> = levels
        .windows(2)
        .map(|pair| pair[1].energy_cm - pair[0].energy_cm)
        .collect();
    assert!(
        gaps.windows(2)
            .all(|pair| pair[0] > pair[1] && pair[1] > 0.)
    );
    assert_eq!(fundamental_cm().to_bits(), 360.855_897_f64.to_bits());
    assert!(NOTICE.contains("10.5281/zenodo.5717023"));
    assert!(NOTICE.contains("CC BY 4.0"));
    assert!(NOTICE.contains("not a harmonic frequency"));
    assert!(NOTICE.contains("39fb14e418451ffd7de174ec279b7f428ea7fefde856dba2de181e35d3e621b4"));
}

#[test]
fn malformed_or_mislabelled_reference_rows_are_refused() {
    for bad in [
        DATA.replace("energy_cm-1", "energy_Ha"),
        DATA.replace("559,1,0", "559,0,0"),
        DATA.replace("559,1,0", "559,1,1"),
        DATA.replace("559,1,0", "1,1,0"),
        DATA.replace("360.855897", "NaN"),
        DATA.replace("360.855897", "inf"),
        DATA.replace("360.855897", "-1"),
        DATA.replace("0.000000", "1.0"),
        DATA.replace("360.855897", "360.855897,1"),
        DATA.replace("2769,5,0,1769.642068\n", ""),
        format!("{DATA}3317,6,0,2113.352055\n"),
    ] {
        assert!(parse(&bad).is_none(), "accepted {bad}");
    }
}
