use super::*;

#[test]
fn exact_selector_checks_reject_redundant_columns_shifted_axes_and_wrong_rank() {
    let p = Position {
        hall_index: 1,
        letter: 'a',
        multiplicity: 1,
        site_symmetry: "1",
        coefficients: [[1, 0, 0], [-2, 0, 0], [2, 0, 0]],
        translation_twenty_fourths: [0, 12, 6],
        rank: 1,
    };
    assert_eq!(selector(&p).unwrap(), [true, false, false]);
    for changed in [
        Position { rank: 2, ..p },
        Position {
            coefficients: [[1, 1, 0], [0; 3], [0; 3]],
            ..p
        },
        Position {
            coefficients: [[2, 0, 0], [0; 3], [0; 3]],
            ..p
        },
        Position {
            translation_twenty_fourths: [1, 12, 6],
            ..p
        },
    ] {
        assert_eq!(selector(&changed).unwrap_err().code(), "INVALID_INPUT");
    }
    assert_eq!(
        selector(&Position {
            coefficients: [[0; 3]; 3],
            rank: 0,
            ..p
        })
        .unwrap(),
        [false; 3]
    );
}
