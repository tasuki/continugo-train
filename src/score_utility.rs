//! KataGo-style bounded score utilities. Scores enter in board-area units;
//! centers and curve widths are in points. The center is fixed for one search.
use serde::Serialize;

#[derive(clap::Args, Clone, Copy, Debug, serde::Deserialize, Serialize, PartialEq)]
pub struct UtilityConfig {
    #[arg(long, default_value_t = 1.0)]
    pub win_loss_utility_factor: f64,
    #[arg(long, default_value_t = 0.1)]
    pub static_score_utility_factor: f64,
    #[arg(long, default_value_t = 0.3)]
    pub dynamic_score_utility_factor: f64,
    /// Fraction of root expected score nudged toward zero (displacement capped).
    #[arg(long, default_value_t = 0.2)]
    pub dynamic_score_center_zero_weight: f64,
    /// Dynamic width and maximum center displacement, in sqrt(board area) units.
    #[arg(long, default_value_t = 0.75)]
    pub dynamic_score_center_scale: f64,
}

impl Default for UtilityConfig {
    fn default() -> Self {
        Self {
            win_loss_utility_factor: 1.0,
            static_score_utility_factor: 0.1,
            dynamic_score_utility_factor: 0.3,
            dynamic_score_center_zero_weight: 0.2,
            dynamic_score_center_scale: 0.75,
        }
    }
}

impl UtilityConfig {
    pub fn validate(self) -> Result<(), String> {
        let factors = [
            self.win_loss_utility_factor,
            self.static_score_utility_factor,
            self.dynamic_score_utility_factor,
        ];
        if factors
            .iter()
            .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
            || factors.iter().sum::<f64>() == 0.0
        {
            return Err(
                "utility factors must be finite and in [0,1], with a positive total".into(),
            );
        }
        if !self.dynamic_score_center_zero_weight.is_finite()
            || !(0.0..=1.0).contains(&self.dynamic_score_center_zero_weight)
            || !self.dynamic_score_center_scale.is_finite()
            || !(0.2..=5.0).contains(&self.dynamic_score_center_scale)
        {
            return Err(
                "dynamic score center needs zero weight in [0,1] and scale in [0.2,5]".into(),
            );
        }
        Ok(())
    }

    pub fn center(self, root_points: f64, board_size: f64) -> f64 {
        let cap = self.dynamic_score_center_scale * board_size;
        root_points - (root_points * self.dynamic_score_center_zero_weight).clamp(-cap, cap)
    }

    /// Convenience for pure-outcome and pure-static controls.
    pub fn outcome_only() -> Self {
        Self {
            static_score_utility_factor: 0.0,
            dynamic_score_utility_factor: 0.0,
            ..Self::default()
        }
    }
}

pub fn score_value(points: f64, center: f64, width: f64) -> f64 {
    std::f64::consts::FRAC_2_PI * ((points - center) / width).atan()
}

/// Gaussian expectation, using the same +/-5 sigma, 0.1 sigma quadrature
/// convention as KataGo's score-value table construction (without its table
/// discretization/interpolation). Symmetric pairs preserve oddness exactly.
pub fn expected_score_value(mean: f64, stdev: f64, center: f64, width: f64) -> f64 {
    if stdev == 0.0 {
        return score_value(mean, center, width);
    }
    // Normal weights are independent of every search/position.
    static WEIGHTS: std::sync::OnceLock<([f64; 50], f64)> = std::sync::OnceLock::new();
    let (weights, total) = WEIGHTS.get_or_init(|| {
        let weights = std::array::from_fn(|i| (-0.5 * ((i + 1) as f64 / 10.0).powi(2)).exp());
        let total = 1.0 + 2.0 * weights.iter().sum::<f64>();
        (weights, total)
    });
    let mut sum = score_value(mean, center, width);
    for (i, weight) in weights.iter().enumerate() {
        let delta = stdev * ((i + 1) as f64 / 10.0);
        sum += weight
            * (score_value(mean + delta, center, width) + score_value(mean - delta, center, width));
    }
    sum / total
}

/// Immutable per-search reference in Black's perspective. No tree is reused
/// between searches; each fresh neural root initializes this from its critic.
#[derive(Clone, Copy, Debug)]
pub struct UtilityContext {
    pub config: UtilityConfig,
    pub board_size: f64,
    pub center_black: f64,
}

impl UtilityContext {
    pub fn new(config: UtilityConfig, board_size: f64, root_points_black: f64) -> Self {
        Self {
            config,
            board_size,
            center_black: config.center(root_points_black, board_size),
        }
    }

    pub fn score(self, mean: f64, stdev: f64, perspective: f64) -> f64 {
        let area = self.board_size.powi(2);
        self.score_points(mean * area, stdev * area, perspective)
    }

    pub fn score_points(self, mean: f64, stdev: f64, perspective: f64) -> f64 {
        let mut score = 0.0;
        if self.config.static_score_utility_factor != 0.0 {
            score += self.config.static_score_utility_factor
                * expected_score_value(mean, stdev, 0.0, 2.0 * self.board_size);
        }
        if self.config.dynamic_score_utility_factor != 0.0 {
            score += self.config.dynamic_score_utility_factor
                * expected_score_value(
                    mean,
                    stdev,
                    perspective * self.center_black,
                    self.config.dynamic_score_center_scale * self.board_size,
                );
        }
        score
    }

    /// Expected score utility lost by deducting points at the root estimate.
    /// Outcome is untouched; the center and uncertainty stay fixed.
    pub fn point_cost(self, mean: f64, stdev: f64, points: f64, perspective: f64) -> f64 {
        let area = self.board_size.powi(2);
        (self.score_points(mean * area, stdev * area, perspective)
            - self.score_points(mean * area - points, stdev * area, perspective))
        .max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_centers_symmetry_and_bounds() {
        let config = UtilityConfig::default();
        for size in [9.0, 13.0, 19.0] {
            assert_eq!(score_value(2.0 * size, 0.0, 2.0 * size), 0.5);
            assert_eq!(
                config.center(50.0, size),
                50.0 - (10.0_f64).min(0.75 * size)
            );
            assert_eq!(config.center(-50.0, size), -config.center(50.0, size));
            let context = UtilityContext::new(config, size, 80.0);
            for sigma in [0.0, 0.1, 10.0, 100.0, 1000.0] {
                let mut last = -2.0;
                for points in [-500.0, -100.0, -10.0, 0.0, 10.0, 100.0, 500.0] {
                    let u = context.score_points(points, sigma, 1.0);
                    assert!((u + context.score_points(-points, sigma, -1.0)).abs() < 1e-12);
                    assert!(u >= last && u.abs() <= 0.4 + 1e-12);
                    last = u;
                }
            }
        }
        assert_eq!(config.center(100.0, 19.0), 85.75);
        assert_eq!(config.center(50.0, 19.0), 40.0);
    }

    #[test]
    fn integrates_uncertainty_and_converts_normalized_units() {
        assert!(expected_score_value(20.0, 40.0, 0.0, 38.0) < score_value(20.0, 0.0, 38.0));
        assert_eq!(expected_score_value(0.0, 1000.0, 0.0, 38.0), 0.0);
        let c = UtilityContext::new(UtilityConfig::default(), 19.0, 50.0);
        assert_eq!(
            c.score(20.0 / 361.0, 5.0 / 361.0, 1.0),
            c.score_points(20.0, 5.0, 1.0)
        );
        assert!(c.point_cost(50.0 / 361.0, 0.0, 5.0, 1.0) > 0.0);
        assert_eq!(c.point_cost(0.0, 0.0, 0.0, 1.0), 0.0);
    }

    #[test]
    fn native_cli_defaults_match_configuration_and_reject_old_flag() {
        #[derive(clap::Parser)]
        struct Args {
            #[command(flatten)]
            utility: UtilityConfig,
        }
        use clap::Parser;
        assert_eq!(
            Args::try_parse_from(["test"]).unwrap().utility,
            UtilityConfig::default()
        );
        assert!(Args::try_parse_from(["test", "--score-weight", "0.5"]).is_err());
    }

    #[test]
    fn invalid_configurations() {
        for bad in [-1.0, 1.1, f64::NAN, f64::INFINITY] {
            assert!(
                UtilityConfig {
                    static_score_utility_factor: bad,
                    ..UtilityConfig::default()
                }
                .validate()
                .is_err()
            );
            assert!(
                UtilityConfig {
                    dynamic_score_center_zero_weight: bad,
                    ..UtilityConfig::default()
                }
                .validate()
                .is_err()
            );
        }
        assert!(
            UtilityConfig {
                dynamic_score_center_scale: 0.0,
                ..UtilityConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(UtilityConfig::default().validate().is_ok());
    }
}
