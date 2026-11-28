//! Linear score utility: one unit per 100 board points, without clipping.
//! Inputs are board-area-normalized; the utility scale is board-independent.

pub const SCORE_LINEAR_POINTS: f64 = 100.0;

pub fn score_utility(mean: f64, _stdev: f64, board_size: f64) -> f64 {
    // E[S] is exactly the mean. Uncertainty does not affect a linear objective.
    mean * board_size.powi(2) / SCORE_LINEAR_POINTS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_point_scale_linear_odd_and_independent_of_uncertainty() {
        for size in [9.0_f64, 13.0, 19.0] {
            let area = size.powi(2);
            for sigma_points in [0.0, 0.1, 10.0, 180.0, 361.0, 722.0, 3610.0] {
                for points in [-500.0, -100.0, -50.0, 0.0, 50.0, 100.0, 500.0] {
                    let u = score_utility(points / area, sigma_points / area, size);
                    assert!((u - points / 100.0).abs() < 1e-14);
                    assert_eq!(u, -score_utility(-points / area, sigma_points / area, size));
                    let lower = score_utility((points - 50.0) / area, sigma_points / area, size);
                    assert!((u - lower - 0.5).abs() < 1e-14);
                }
            }
            assert!(score_utility(-500.0 / area, 0.0, size) < -1.0);
        }
    }
}
