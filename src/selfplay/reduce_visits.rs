//! KataGo-style reduction for the expensive training tier, using raw SGF win estimates.

use continugo_rules::Color;

pub(crate) const DOMAIN: &str = "post-move-win-pct-v1";
const LOOKBACK: usize = 3;
const PCT_SCALE: i32 = 1000; // 100.0%, in tenths of a percentage point
const THRESHOLD: i32 = 950;
const RAMP_SQUARED: u64 = ((PCT_SCALE - THRESHOLD) * (PCT_SCALE - THRESHOLD)) as u64;
const MIN_WEIGHT: f64 = 0.1;

#[derive(Default)]
pub(crate) struct History([Option<i32>; LOOKBACK]);

impl History {
    pub(crate) fn observe(&mut self, mover: Color, pct: Option<f64>) {
        self.0.rotate_left(1);
        self.0[LOOKBACK - 1] = pct.filter(|p| (0.0..=100.0).contains(p)).map(|p| {
            let win = (p * 10.0).round() as i32;
            if mover == Color::Black {
                win
            } else {
                PCT_SCALE - win
            }
        });
    }

    /// The caller has already selected the expensive tier. Cheap and evaluation
    /// searches do not use this budget or weight.
    pub(crate) fn expensive_budget(&self, cheap: u32, full: u32) -> (u32, f64) {
        let [Some(a), Some(b), Some(c)] = self.0 else {
            return (full, 1.0);
        };
        let floor = a.min(b).min(c).max(PCT_SCALE - a.max(b).max(c));
        if floor <= THRESHOLD || full <= cheap {
            return (full, 1.0);
        }
        let excess = (floor - THRESHOLD) as u64;
        let reduction = excess * excess;
        // Round the new cap half up. Integer arithmetic makes SGF audits
        // reproduce the cap even at rounding boundaries.
        let visits = (u64::from(full) * RAMP_SQUARED - u64::from(full - cheap) * reduction
            + RAMP_SQUARED / 2)
            / RAMP_SQUARED;
        let fraction = reduction as f64 / RAMP_SQUARED as f64;
        (visits as u32, (1.0 - fraction) + fraction * MIN_WEIGHT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_three_plies_agreeing_on_the_same_favorite() {
        let mut history = History::default();
        history.observe(Color::White, Some(99.0));
        history.observe(Color::Black, Some(1.0));
        assert_eq!(history.expensive_budget(100, 500), (500, 1.0));
        history.observe(Color::White, Some(98.0));
        let (visits, weight) = history.expensive_budget(100, 500);
        assert_eq!(visits, 356);
        assert!((weight - 0.676).abs() < 1e-12);
        history.observe(Color::Black, Some(95.0)); // Different favorite.
        assert_eq!(history.expensive_budget(100, 500), (500, 1.0));
        history.observe(Color::White, Some(0.0));
        history.observe(Color::Black, Some(100.0));
        assert_eq!(history.expensive_budget(100, 500), (500, 1.0)); // Exactly 95%.
        history.observe(Color::White, Some(0.0));
        assert_eq!(history.expensive_budget(100, 500), (100, 0.1));
        assert_eq!(history.expensive_budget(100, 100), (100, 1.0));
        history.observe(Color::Black, None);
        assert_eq!(history.expensive_budget(100, 500), (500, 1.0));
    }

    #[test]
    fn rounds_the_new_cap_half_up() {
        let mut history = History::default();
        for (mover, pct) in [
            (Color::Black, 97.5),
            (Color::White, 2.5),
            (Color::Black, 97.5),
        ] {
            history.observe(mover, Some(pct));
        }
        // A 25% reduction through the range is 0.5 visits here.
        assert_eq!(history.expensive_budget(100, 102).0, 102);
    }
}
