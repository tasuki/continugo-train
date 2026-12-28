//! Schema 7: schema-6 geometry with three recent-move markers after occupancy.

use super::{CoarseProfile, FeatureExtractor, history, schema6};
use continugo_rules::Game;

pub use schema6::{MOVE_FEATURES, count_feature, scalar_feature};
pub const VERSION: u32 = 7;
pub const COARSE_PLANES: [&str; 17] = [
    "friendly_stones",
    "enemy_stones",
    "enemy_move_1_ago_coverage",
    "friendly_move_2_ago_coverage",
    "enemy_move_3_ago_coverage",
    "friendly_group_size",
    "enemy_group_size",
    "friendly_group_liberty_area",
    "enemy_group_liberty_area",
    "friendly_liberty_centers",
    "enemy_liberty_centers",
    "friendly_liberty_footprints",
    "enemy_liberty_footprints",
    "left_border",
    "right_border",
    "top_border",
    "bottom_border",
];

pub(super) fn build<const PROFILE: bool>(
    game: &Game,
    density: usize,
    retain_geometry: bool,
) -> Result<(FeatureExtractor<'_>, CoarseProfile), String> {
    let (mut extractor, mut profile) =
        FeatureExtractor::build_base::<PROFILE>(game, density, schema6::VERSION, retain_geometry)?;
    history::insert::<PROFILE>(&mut extractor, &mut profile);
    Ok((extractor, profile))
}
