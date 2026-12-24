//! Evaluation-only resignation policy, shared with stateless browser requests.
use continugo_rules::{Game, sgf};
use serde_json::json;

pub const REQUIRED_TURNS: usize = 5;
pub const SGF_PROPERTY: &str = "CGRESIGN";

#[derive(Default)]
pub struct Streak(usize);
impl Streak {
    /// Observe the same rounded, mover-relative estimate shown in the move comment.
    pub fn observe(&mut self, win_pct: Option<f64>) -> bool {
        self.0 = if win_pct.is_some_and(|pct| (0.0..1.0).contains(&pct)) {
            self.0 + 1
        } else {
            0
        };
        self.0 >= REQUIRED_TURNS
    }

    /// Return the SGF note if the searched candidate should be left unplayed.
    pub fn after_candidate(
        &mut self,
        child: &Game,
        win_pct: Option<f64>,
    ) -> Result<Option<String>, String> {
        // If the candidate finishes the game, keep the natural scored result.
        if child.is_finished() || !self.observe(win_pct) {
            return Ok(None);
        }
        let play = *child
            .record()
            .last()
            .ok_or("missing resignation candidate")?;
        Ok(Some(
            json!({"candidate": sgf::encode_play(play)?, "win_pct": win_pct}).to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_displayed_threshold_and_reset() {
        let mut streak = Streak::default();
        for reset in [Some(1.0), None, Some(f64::NAN)] {
            for _ in 0..4 {
                assert!(!streak.observe(Some(0.9)));
            }
            assert!(!streak.observe(reset));
        }
        for _ in 0..4 {
            assert!(!streak.observe(Some(0.0)));
        }
        assert!(streak.observe(Some(0.9)));
    }

    #[test]
    fn natural_finish_takes_precedence() {
        let mut streak = Streak::default();
        for _ in 0..4 {
            assert!(!streak.observe(Some(0.9)));
        }
        let game = Game::new(continugo_rules::Board::default()).pass().unwrap();
        assert!(streak.after_candidate(&game, Some(0.0)).unwrap().is_some());
        assert!(
            streak
                .after_candidate(&game.pass().unwrap(), Some(0.0))
                .unwrap()
                .is_none()
        );
    }
}
