use super::*;

#[test]
fn exact_rank_and_pivot_solutions_cover_nonleading_columns() {
    for (rows, rank) in [
        ([[0, 0, 0]; 3], 0),
        ([[0, 0, -2], [0, 0, 0], [0, 0, 0]], 1),
        ([[0, -2, 1], [0, 1, -2], [0, 0, 0]], 2),
        ([[-2, 1, 0], [0, -2, 1], [1, 0, -2]], 3),
    ] {
        let op = Operation {
            rotation: std::array::from_fn(|i| {
                std::array::from_fn(|j| rows[i][j] + i32::from(i == j))
            }),
            translation: [0.; 3],
        };
        let system = System::select(&[op]);
        assert_eq!(system.rank(), rank);
        let expected = [0.173, -0.319, 0.727];
        let rhs = system
            .constraints
            .map(|c| (0..3).map(|i| c.row[i] as f64 * expected[i]).sum());
        let actual = system.solve(rhs);
        for row in rows {
            let error = (0..3)
                .map(|i| f64::from(row[i]) * (actual[i] - expected[i]))
                .sum::<f64>();
            assert!(error.abs() < 1e-14);
        }
    }
}
