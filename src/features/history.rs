//! Recent placement coverage shared by schemas with move history.

use super::{CoarseProfile, FeatureExtractor, raster};
use continugo_rules::Play;
use std::time::Instant;

pub(super) fn insert<const PROFILE: bool>(
    extractor: &mut FeatureExtractor<'_>,
    profile: &mut CoarseProfile,
) {
    const OCCUPANCY_PLANES: usize = 2;
    const HISTORY_PLANES: usize = 3;
    let tick = PROFILE.then(Instant::now);
    let area = extractor.resolution.pow(2);
    let base_len = extractor.coarse.len();
    let start = OCCUPANCY_PLANES * area;
    let end = (OCCUPANCY_PLANES + HISTORY_PLANES) * area;
    extractor
        .coarse
        .resize(base_len + HISTORY_PLANES * area, 0.0);
    extractor.coarse.copy_within(start..base_len, end);
    extractor.coarse[start..end].fill(0.0);

    let edges = extractor.raster_bounds();
    let radius = extractor.game.board().stone_radius();
    for (lag, play) in extractor
        .game
        .record()
        .iter()
        .rev()
        .take(HISTORY_PLANES)
        .enumerate()
    {
        // A pass consumes its slot; absent history stays zero. Use recorded
        // placements, including captured stones, with the occupancy raster.
        if let Play::Place(stone) = play {
            let plane = start + lag * area;
            raster::paint_on_grid(
                &mut extractor.coarse[plane..plane + area],
                radius,
                stone.spot,
                &edges,
                extractor.centered_grid.is_some(),
            );
        }
    }
    if let Some(tick) = tick {
        profile.painting.record(tick);
        profile.raster.history.record(tick);
    }
}
