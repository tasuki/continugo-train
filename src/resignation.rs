//! Evaluation-only resignation policy, shared with stateless browser requests.
use crate::inference::Evaluator;
use continugo_rules::Game;

pub const REQUIRED_TURNS: usize = 5;

pub fn win_pct(game: &Game, evaluator: &mut dyn Evaluator) -> Result<f64, String> {
    let estimate = evaluator.estimate(game)?;
    estimate.utility(0.0, f64::from(game.board().size()))?;
    Ok(50.0 * (estimate.value + 1.0))
}

#[derive(Default)]
pub struct Streak(usize);
impl Streak {
    pub fn observe(&mut self, win_pct: f64) -> bool {
        self.0 = if win_pct.is_finite() && win_pct < 1.0 {
            self.0 + 1
        } else {
            0
        };
        self.0 >= REQUIRED_TURNS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_threshold_and_reset() {
        let mut streak = Streak::default();
        for _ in 0..4 {
            assert!(!streak.observe(0.99));
        }
        assert!(!streak.observe(1.0));
        for _ in 0..4 {
            assert!(!streak.observe(0.0));
        }
        assert!(streak.observe(0.99));
        assert!(!streak.observe(f64::NAN));
    }
}
