//! Hierarchical root-policy temperature, before placement-only Dirichlet noise.
//!
//! KataGo 52df93bffb4d8937a2abfeafa17a152ba6a5dd01:
//! cpp/configs/training/selfplay1.cfg and cpp/search/searchhelpers.cpp
//! (maybeAddPolicyNoiseAndTemp, interpolateEarly). Unlike KataGo's flat policy,
//! we temper coarse+pass jointly and fine conditionals separately.

pub const EARLY: f64 = 1.25;
pub const LATE: f64 = 1.1;
pub const HALFLIFE: f64 = 19.0;

pub(super) fn schedule(moves_played: usize, board_size: i32) -> f64 {
    let halflives = moves_played as f64 / HALFLIFE * 19.0 / f64::from(board_size);
    LATE + (EARLY - LATE) * 0.5_f64.powf(halflives)
}

pub(super) fn logit(value: f32, temperature: f64) -> f32 {
    if temperature == 1.0 {
        value
    } else {
        (f64::from(value) / temperature) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::{normalization, root_noise};

    #[test]
    fn katago_schedule_counts_individual_moves_and_scales_by_width() {
        for size in [9, 13, 19] {
            for (halflives, expected) in [(0, 1.25), (1, 1.175), (2, 1.1375)] {
                assert!((schedule(halflives * size as usize, size) - expected).abs() < 1e-12);
            }
            assert!((schedule(10000, size) - LATE).abs() < 1e-12);
        }
    }

    #[test]
    fn identity_preserves_logits_and_masks_exactly() {
        for value in [0.0, -0.0, 1000.0, -1000.0, f32::NEG_INFINITY] {
            assert_eq!(logit(value, 1.0).to_bits(), value.to_bits());
        }
        assert_eq!(logit(f32::NEG_INFINITY, EARLY), f32::NEG_INFINITY);
    }

    #[test]
    fn coarse_pass_and_fine_odds_are_tempered_before_noise_and_pruning() {
        let cells = [2.0, -1.0, 0.0];
        let pass = 1.0;
        let tempered = cells.map(|x| logit(x, EARLY));
        let tempered_pass = logit(pass, EARLY);
        let (original, original_pass) = normalization::cell_log_probs(&cells, pass, &[true; 3]);
        let (policy, pass_logp) =
            normalization::cell_log_probs(&tempered, tempered_pass, &[true; 3]);
        assert!(((policy[0] - policy[1]) - (original[0] - original[1]) / EARLY).abs() < 1e-6);
        assert!(((policy[0] - pass_logp) - (original[0] - original_pass) / EARLY).abs() < 1e-6);
        assert_ne!(pass_logp, original_pass);
        let noisy = root_noise::cell_weights(&tempered, 17);
        assert_ne!(noisy, root_noise::cell_weights(&cells, 17));
        for nonempty in [[true; 3], [false, true, false]] {
            let (_, noisy_pass) = normalization::cell_log_probs_with_weights(
                &tempered,
                tempered_pass,
                &nonempty,
                &noisy,
            );
            assert_eq!(pass_logp, noisy_pass);
        }
        // Within-cell normalization cancels in the log odds.
        let fine = [3.0, -2.0];
        assert!(
            (f64::from(logit(fine[0], EARLY) - logit(fine[1], EARLY))
                - f64::from(fine[0] - fine[1]) / EARLY)
                .abs()
                < 1e-6
        );
    }
}
