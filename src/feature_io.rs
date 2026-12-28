//! CGFEAT02 tensor packet, including validated final score/ownership targets.

use crate::{
    features::{FeatureExtractor, SCHEMA_VERSION, coarse_planes, move_features},
    replay::{ReplayPosition, player_index},
};
use continugo_rules::{Action, COORDINATE_ACTIONS};
use std::time::Instant;

/// Disjoint CPU stages, excluding replay, target-cell selection and pipe writes.
#[derive(Default, serde::Serialize)]
pub struct FeatureTimings {
    pub coarse_seconds: f64,
    pub exact_seconds: f64,
    pub serialization_seconds: f64,
}

/// Only cells with positive placement visits need exact features for hierarchical
/// training. The coarse loss still normalizes over every cell and pass.
pub fn target_cell_actions(sample: &ReplayPosition, density: usize) -> Result<Vec<Action>, String> {
    target_cell_actions_with_schema(sample, density, SCHEMA_VERSION)
}

pub fn target_cell_actions_with_schema(
    sample: &ReplayPosition,
    density: usize,
    schema: u32,
) -> Result<Vec<Action>, String> {
    let resolution = crate::features::resolution_for_board(sample.game.board(), density, schema)?;
    let grid = crate::cells::Partition::new(resolution, schema);
    let targets = sample
        .policy
        .as_deref()
        .unwrap_or_default()
        .iter()
        .filter(|target| target.visits > 0 && target.action < COORDINATE_ACTIONS);
    if schema < 8 {
        return Ok(grid.actions(&targets.map(|t| grid.cell(t.action)).collect::<Vec<_>>()));
    }
    // Include the inverse images of all D4 target cells. Hard cell ownership
    // does not commute with reflection at integer coordinates on cell edges.
    // Swapping axes needs no extra cases because the grid is square.
    let axis = |c: usize| {
        let plain = grid.axis_coordinates(grid.axis_cell(c));
        let reflected = (c != 0).then(|| grid.axis_coordinates(grid.axis_cell(1000 - c)));
        let mut coordinates: Vec<_> = plain
            .chain(
                reflected
                    .into_iter()
                    .flatten()
                    .filter(|&x| x != 0)
                    .map(|x| 1000 - x),
            )
            .collect();
        coordinates.sort_unstable();
        coordinates.dedup();
        coordinates
    };
    let mut ids = Vec::new();
    for t in targets {
        let xs = axis(t.action as usize % 1000);
        for y in axis(t.action as usize / 1000) {
            ids.extend(xs.iter().map(|&x| (x + 1000 * y) as u32));
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids
        .into_iter()
        .map(|id| Action::from_index(id).unwrap())
        .collect())
}

pub fn encode_position(
    sample: &ReplayPosition,
    ply: usize,
    density: usize,
    actions: &[Action],
    full_domain: bool,
) -> Result<Vec<u8>, String> {
    encode::<false>(sample, ply, density, actions, full_domain, SCHEMA_VERSION)
        .map(|(packet, _)| packet)
}

pub fn encode_position_profiled(
    sample: &ReplayPosition,
    ply: usize,
    density: usize,
    actions: &[Action],
    full_domain: bool,
) -> Result<(Vec<u8>, FeatureTimings), String> {
    encode::<true>(sample, ply, density, actions, full_domain, SCHEMA_VERSION)
}

pub fn encode_position_schema(
    sample: &ReplayPosition,
    ply: usize,
    density: usize,
    actions: &[Action],
    full_domain: bool,
    schema: u32,
    profile: bool,
) -> Result<(Vec<u8>, FeatureTimings), String> {
    if profile {
        encode::<true>(sample, ply, density, actions, full_domain, schema)
    } else {
        encode::<false>(sample, ply, density, actions, full_domain, schema)
    }
}

fn encode<const PROFILE: bool>(
    sample: &ReplayPosition,
    ply: usize,
    density: usize,
    actions: &[Action],
    full_domain: bool,
    schema: u32,
) -> Result<(Vec<u8>, FeatureTimings), String> {
    let mut timings = FeatureTimings::default();
    let tick = PROFILE.then(Instant::now);
    let extractor = FeatureExtractor::with_schema(&sample.game, density, schema)?;
    if let Some(tick) = tick {
        timings.coarse_seconds = tick.elapsed().as_secs_f64();
    }
    let tick = PROFILE.then(Instant::now);
    let moves = extractor.moves(actions)?;
    if let Some(tick) = tick {
        timings.exact_seconds = tick.elapsed().as_secs_f64();
    }
    let tick = PROFILE.then(Instant::now);
    let policy = sample.policy.as_deref().unwrap_or_default();
    let ownership = sample
        .final_targets
        .as_ref()
        .map(|t| t.ownership_with_schema(extractor.resolution, schema));
    let sign = if player_index(sample.game.on_move()) == 0 {
        1.0
    } else {
        -1.0
    };
    let score = sample.final_targets.as_ref().map_or(0.0, |t| {
        if schema < 7 {
            return t.score * sign;
        }
        let k = (sample.game.komi() / f64::from(sample.game.board().size()).powi(2)) as f32;
        (t.score - k) * sign
    });
    let length = 68
        + if schema >= 7 { 4 } else { 0 }
        + extractor.resolution * extractor.resolution * 4
        + extractor.coarse.len() * 4
        + moves.exact.len() * 4
        + actions.len() * 5
        + policy.len() * 8;
    let mut packet = Vec::with_capacity(length);
    packet.extend_from_slice(b"CGFEAT02");
    for number in [
        schema,
        coarse_planes(schema)?.len() as u32,
        move_features(schema)?.len() as u32,
        sample.game.board().size() as u32,
        sample.game.board().diameter() as u32,
        extractor.resolution as u32,
        u32::try_from(ply).map_err(|_| "ply exceeds packet range")?,
        player_index(sample.game.on_move()),
        actions.len() as u32,
        policy.len() as u32,
        u32::from(sample.outcome.is_some()),
        sample.outcome.unwrap_or(0.0).to_bits(),
        density as u32,
        u32::from(full_domain),
    ] {
        packet.extend_from_slice(&number.to_le_bytes());
    }
    packet.extend_from_slice(&score.to_le_bytes());
    if schema >= 7 {
        let komi =
            -sign * (sample.game.komi() / f64::from(sample.game.board().size()).powi(2)) as f32;
        packet.extend_from_slice(&komi.to_le_bytes());
    }
    for &number in extractor.coarse.iter().chain(&moves.exact) {
        packet.extend_from_slice(&number.to_le_bytes());
    }
    packet.extend_from_slice(&moves.legal);
    for action in actions {
        packet.extend_from_slice(&action.index().to_le_bytes());
    }
    for target in policy {
        packet.extend_from_slice(&target.action.to_le_bytes());
    }
    for target in policy {
        packet.extend_from_slice(&target.visits.to_le_bytes());
    }
    for i in 0..extractor.resolution * extractor.resolution {
        let value = ownership.as_ref().map_or(0.0, |raster| raster[i] * sign);
        packet.extend_from_slice(&value.to_le_bytes());
    }
    debug_assert_eq!(packet.len(), length);
    if let Some(tick) = tick {
        timings.serialization_seconds = tick.elapsed().as_secs_f64();
    }
    Ok((packet, timings))
}
