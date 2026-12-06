//! Per-query spatial root noise. Cached encoder outputs are never modified.
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Gamma};

pub const TOTAL_CONCENTRATION: f64 = 11.0;
pub const MIXING_WEIGHT: f64 = 0.25;

/// Conditional placement log weights over the full finite coarse-cell domain.
/// A separate seed stream makes noise independent of batching and geometry RNG.
pub(super) fn cell_weights(cells: &[f32], seed: u64) -> Vec<f32> {
    let count = cells.iter().filter(|x| x.is_finite()).count();
    if count == 0 {
        return cells.to_vec();
    }
    let maximum = cells
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = cells
        .iter()
        .filter(|x| x.is_finite())
        .map(|&x| (f64::from(x) - maximum).exp())
        .sum();
    let gamma = Gamma::new(TOTAL_CONCENTRATION / count as f64, 1.0).unwrap();
    let mut rng = StdRng::seed_from_u64(seed ^ 0x726f6f746e6f6973);
    let draws: Vec<f64> = cells
        .iter()
        .map(|x| {
            if x.is_finite() {
                gamma.sample(&mut rng)
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = draws.iter().sum();
    assert!(
        total.is_finite() && total > 0.0,
        "invalid Dirichlet gamma sum"
    );
    cells
        .iter()
        .zip(draws)
        .map(|(&logit, draw)| {
            if !logit.is_finite() {
                return f32::NEG_INFINITY;
            }
            let policy = (1.0 - MIXING_WEIGHT).ln() + f64::from(logit) - maximum - sum.ln();
            let noise = MIXING_WEIGHT.ln() + (draw / total).ln();
            let high = policy.max(noise);
            (high + ((policy - high).exp() + (noise - high).exp()).ln()) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_reproducible_full_grid_noise_at_multiple_resolutions() {
        for width in [38, 54, 78] {
            let cells = vec![0.0; width * width];
            let noisy = cell_weights(&cells, 17);
            assert_eq!(noisy, cell_weights(&cells, 17));
            assert_ne!(noisy, cell_weights(&cells, 18));
            let sum: f64 = noisy.iter().map(|&x| f64::from(x).exp()).sum();
            assert!((sum - 1.0).abs() < 1e-6);
            let floor = (1.0 - MIXING_WEIGHT) / cells.len() as f64;
            assert!(
                noisy
                    .iter()
                    .all(|&x| f64::from(x).exp() >= floor * (1.0 - 1e-6))
            );
            assert!(
                noisy
                    .iter()
                    .any(|&x| f64::from(x).exp() > 2.0 / cells.len() as f64)
            );
        }
    }

    #[test]
    fn masked_and_extreme_logits_are_safe() {
        let noisy = cell_weights(&[1000.0, -1000.0, f32::NEG_INFINITY], 42);
        assert!(noisy[..2].iter().all(|x| x.is_finite()));
        assert_eq!(noisy[2], f32::NEG_INFINITY);
        assert_eq!(cell_weights(&[], 0), Vec::<f32>::new());
        assert_eq!(cell_weights(&[f32::NEG_INFINITY], 0), [f32::NEG_INFINITY]);
    }
}
