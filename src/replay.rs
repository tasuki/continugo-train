//! Validated SGF replay. Targets belong to PRE-move positions. A value label
//! requires natural completion AND RE matching authoritative scoring. ReplayGame
//! retains immutable snapshots so offline loaders replay/score once per game.
//! Recorded ko recaptures and their visit counts are preserved; live legality
//! masks exclude them, and training drops only their forbidden visit mass.

use crate::{selfplay::reduce_visits, targets::FinalTargets};
use continugo_rules::{Action, Board, COORD_RANGE, Color, Game, Play, sgf, territory};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, sync::Arc};

#[derive(Clone, Debug)]
pub struct PolicyTarget {
    pub action: u32,
    pub visits: u32,
}

pub struct ReplayPosition {
    pub game: Game,
    pub policy: Option<Vec<PolicyTarget>>,
    pub outcome: Option<f32>,
    pub final_targets: Option<Arc<FinalTargets>>,
}

pub struct ReplayGame {
    positions: Vec<Game>,
    policies: Vec<Option<Vec<PolicyTarget>>>,
    policy_weights: Vec<f64>,
    black_outcome: Option<f32>,
    final_targets: Option<Arc<FinalTargets>>,
    game_id: String,
    root_comment: Option<serde_json::Value>,
    reduced_visit_schedule_valid: Option<bool>,
    result: Option<String>,
    black_player: Option<String>,
    white_player: Option<String>,
}

/// Metadata, not a second game-record format. Identity hashes SZ + decoded plays,
/// excluding player names, seeds, comments and search targets to prevent split leaks.
#[derive(Debug, Serialize)]
pub struct GameInfo {
    pub game_id: String,
    pub board_size: i32,
    pub komi: f64,
    pub diameter: i32,
    pub resolution: usize,
    pub moves: usize,
    pub completed: bool,
    pub labeled: bool,
    pub eligible_plies: Vec<usize>,
    /// Real-policy plies enabled for policy loss, including unlabeled games for audit.
    pub policy_training_plies: Vec<usize>,
    /// Policy loss weight for each move, indexed by ply.
    pub policy_weights: Vec<f64>,
    /// Shared-codec metadata for supervised loop artifact validation, not rules.
    pub root_comment: Option<serde_json::Value>,
    pub policy_visit_totals: Vec<Option<u64>>,
    /// Whether visits and weights match the recorded reduction schedule. Legacy games
    /// have no marker. Display/replay can still read a record that fails the audit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reduced_visit_schedule_valid: Option<bool>,
    pub result: Option<String>,
    pub black_player: Option<String>,
    pub white_player: Option<String>,
}

fn property<'a>(properties: &'a [sgf::Property], name: &str) -> Result<Option<&'a str>, String> {
    let matching: Vec<_> = properties.iter().filter(|(key, _)| key == name).collect();
    match matching.as_slice() {
        [] => Ok(None),
        [(_, values)] if values.len() == 1 => Ok(Some(&values[0])),
        _ => Err(format!(
            "{name} must occur at most once with exactly one value"
        )),
    }
}

struct MovePolicy {
    targets: Option<Vec<PolicyTarget>>,
    weight: f64,
    win_pct: Option<f64>,
}

fn policy(properties: &[sgf::Property], game: &Game) -> Result<MovePolicy, String> {
    #[derive(Deserialize)]
    struct Comment {
        policy: Option<Vec<(String, u32)>>,
        policy_weight: Option<f64>,
        win_pct: Option<serde_json::Value>,
        // Legacy SGF boolean. Remove once old SGFs no longer need to be read.
        train_policy: Option<bool>,
    }
    let (targets, weight, win_pct) = match property(properties, "C")? {
        Some(comment) if comment.trim_start().starts_with('{') => {
            let comment = serde_json::from_str::<Comment>(comment)
                .map_err(|e| format!("invalid training comment: {e}"))?;
            if (comment.policy_weight.is_some() || comment.train_policy.is_some())
                && comment.policy.is_none()
            {
                return Err("policy_weight requires real visit-count policy targets".into());
            }
            let weight = match comment.policy_weight {
                Some(weight) if (0.0..=1.0).contains(&weight) => weight,
                Some(_) => return Err("policy_weight must be in [0, 1]".into()),
                None if comment.train_policy == Some(false) => 0.0,
                None => 1.0,
            };
            (
                comment.policy,
                weight,
                comment.win_pct.and_then(|pct| pct.as_f64()),
            )
        }
        _ => (None, 1.0, None),
    };
    let targets = targets
        .map(|pairs| {
            pairs
                .into_iter()
                .map(|(coordinates, visits)| {
                    let action = match sgf::decode_play(&format!("B[{coordinates}]"))? {
                        Play::Pass(_) => Action::PASS.index(),
                        Play::Place(stone) => {
                            let spot = stone.spot;
                            if !(0..COORD_RANGE).contains(&spot.x)
                                || !(0..COORD_RANGE).contains(&spot.y)
                            {
                                return Err("policy coordinates outside action domain".into());
                            }
                            (spot.x + COORD_RANGE * spot.y) as u32
                        }
                    };
                    Ok(PolicyTarget { action, visits })
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .transpose()?;
    if let Some(targets) = &targets {
        if targets.iter().map(|t| u64::from(t.visits)).sum::<u64>() == 0 {
            return Err("policy target has no positive visit mass".into());
        }
        let prepared = game.position().prepare();
        let mut seen = HashSet::new();
        for target in targets {
            let action =
                Action::from_index(target.action).ok_or("policy action outside action domain")?;
            if !seen.insert(action.index()) {
                return Err("duplicate policy action".into());
            }
            if let Some(spot) = action.spot() {
                if prepared
                    .play(continugo_rules::Stone {
                        color: game.on_move(),
                        spot,
                    })
                    .is_none()
                {
                    return Err("illegal policy target: invalid placement".into());
                }
            }
        }
    }
    let weight = if targets.is_some() { weight } else { 0.0 };
    Ok(MovePolicy {
        targets,
        weight,
        win_pct,
    })
}

fn reduced_visit_limits(root: &serde_json::Value) -> Option<(u32, u32)> {
    if root.get("reduce_visits")?.as_str()? != reduce_visits::DOMAIN || !root["opponent"].is_null()
    {
        return None;
    }
    let cheap = u32::try_from(root["search"]["simulations"].as_u64()?).ok()?;
    let full = u32::try_from(root["policy_search"]["simulations"].as_u64()?).ok()?;
    (32 <= cheap && cheap <= full).then_some((cheap, full))
}

impl ReplayGame {
    pub fn load(text: &str) -> Result<Self, String> {
        let record = sgf::decode_record(text)?;
        for (name, _) in record
            .root
            .iter()
            .chain(record.move_properties.iter().flatten())
        {
            if ["AB", "AW", "AE", "PL", "HA", "RU"].contains(&name.as_str()) {
                return Err(format!("unsupported setup/rule property: {name}"));
            }
        }
        let size = property(&record.root, "SZ")?
            .ok_or("SGF is missing SZ")?
            .parse::<i32>()
            .map_err(|e| format!("invalid SZ: {e}"))?;
        let mut game = Game::new(Board::new(size)?).with_komi(record.komi()?)?;
        let mut positions = Vec::with_capacity(record.plays.len() + 1);
        let mut policies = Vec::with_capacity(record.plays.len());
        let mut policy_weights = Vec::with_capacity(record.plays.len());
        let root_comment: Option<serde_json::Value> =
            property(&record.root, "C")?.and_then(|comment| serde_json::from_str(comment).ok());
        let reduced_limits = root_comment.as_ref().and_then(reduced_visit_limits);
        let mut reduced_visit_schedule_valid = root_comment
            .as_ref()
            .and_then(|root| root.get("reduce_visits"))
            .map(|_| reduced_limits.is_some());
        let mut visit_history = reduce_visits::History::default();
        let mut identity = Sha256::new();
        identity.update(b"continugo-game\0");
        identity.update(size.to_le_bytes());
        for (index, &play) in record.plays.iter().enumerate() {
            if play.color() != game.on_move() {
                return Err(format!("wrong player at move {}", index + 1));
            }
            if game.is_finished() {
                return Err("move after natural completion".into());
            }
            let MovePolicy {
                targets,
                weight,
                win_pct,
            } = policy(&record.move_properties[index], &game)
                .map_err(|e| format!("move {}: {e}", index + 1))?;
            if let Some((cheap, full)) = reduced_limits {
                let (expected_visits, expected_weight) = if weight == 0.0 {
                    (cheap, 0.0)
                } else {
                    visit_history.expensive_budget(cheap, full)
                };
                *reduced_visit_schedule_valid.as_mut().unwrap() &= win_pct
                    .is_some_and(|p| (0.0..=100.0).contains(&p))
                    && (weight - expected_weight).abs() <= 1e-12
                    && targets.as_ref().is_some_and(|targets| {
                        targets.iter().map(|t| u64::from(t.visits)).sum::<u64>()
                            == u64::from(expected_visits)
                    });
                visit_history.observe(game.on_move(), win_pct);
            }
            policies.push(targets);
            policy_weights.push(weight);
            positions.push(game.clone());
            let action = match play {
                Play::Place(stone) => (stone.spot.x + 1000 * stone.spot.y) as u32,
                Play::Pass(_) => Action::PASS.index(),
            };
            identity.update(action.to_le_bytes());
            game = game
                .replay(play)
                .map_err(|e| format!("move {}: {e}", index + 1))?;
        }
        let mut final_targets = None;
        let black_outcome = if let Some(re) = property(&record.root, "RE")? {
            if matches!(re, "B+R" | "W+R") {
                if game.is_finished() {
                    return Err("resignation after natural completion".into());
                }
                // Rating evidence only: no outcome, score, ownership or policy
                // training targets are supplied by a resignation.
                policy_weights.fill(0.0);
                None
            } else {
                if !game.is_finished() {
                    return Err("scored RE on a game that did not finish naturally".into());
                }
                let areas = territory::areas(game.position().stones());
                let result = territory::result_with_komi(game.board(), areas, game.komi());
                let expected = sgf::format_result(game.board(), result);
                if re != expected {
                    return Err(format!(
                        "RE {re:?} disagrees with authoritative score {expected:?}"
                    ));
                }
                final_targets = Some(Arc::new(FinalTargets::new(
                    game.position().stones().to_vec(),
                    areas,
                )));
                Some(match result {
                    territory::Outcome::Draw => 0.0,
                    territory::Outcome::Win(Color::Black, _) => 1.0,
                    territory::Outcome::Win(Color::White, _) => -1.0,
                })
            }
        } else {
            None
        };
        positions.push(game);
        Ok(Self {
            positions,
            policies,
            policy_weights,
            black_outcome,
            final_targets,
            game_id: format!("{:x}", identity.finalize()),
            root_comment,
            reduced_visit_schedule_valid,
            result: property(&record.root, "RE")?.map(str::to_owned),
            black_player: property(&record.root, "PB")?.map(str::to_owned),
            white_player: property(&record.root, "PW")?.map(str::to_owned),
        })
    }

    pub fn info(&self, samples_per_diameter: usize) -> Result<GameInfo, String> {
        self.info_with_schema(samples_per_diameter, crate::features::SCHEMA_VERSION)
    }

    pub fn info_with_schema(
        &self,
        samples_per_diameter: usize,
        schema: u32,
    ) -> Result<GameInfo, String> {
        let game = &self.positions[0];
        Ok(GameInfo {
            game_id: self.game_id.clone(),
            board_size: game.board().size(),
            komi: game.komi(),
            diameter: game.board().diameter(),
            resolution: crate::features::resolution_for_board(
                game.board(),
                samples_per_diameter,
                schema,
            )?,
            moves: self.policies.len(),
            root_comment: self.root_comment.clone(),
            result: self.result.clone(),
            black_player: self.black_player.clone(),
            white_player: self.white_player.clone(),
            policy_visit_totals: self
                .policies
                .iter()
                .map(|policy| {
                    policy
                        .as_ref()
                        .map(|targets| targets.iter().map(|t| u64::from(t.visits)).sum())
                })
                .collect(),
            reduced_visit_schedule_valid: self.reduced_visit_schedule_valid,
            completed: self.positions.last().unwrap().is_finished()
                || self
                    .result
                    .as_deref()
                    .is_some_and(|re| matches!(re, "B+R" | "W+R")),
            labeled: self.black_outcome.is_some(),
            policy_training_plies: self
                .policy_weights
                .iter()
                .enumerate()
                .filter_map(|(ply, &weight)| (weight > 0.0).then_some(ply))
                .collect(),
            policy_weights: self.policy_weights.clone(),
            eligible_plies: self
                .policies
                .iter()
                .enumerate()
                .filter_map(|(ply, policy)| {
                    (self.black_outcome.is_some() && policy.is_some()).then_some(ply)
                })
                .collect(),
        })
    }

    /// Display geometry from authoritative replay, never reconstructed Python rules.
    pub fn viewer_position(&self, ply: usize) -> Result<serde_json::Value, String> {
        let game = self.positions.get(ply).ok_or("ply beyond record")?;
        let play = self
            .positions
            .get(ply + 1)
            .and_then(|next| next.record().last())
            .ok_or("no move at ply")?;
        let action = match play {
            Play::Place(stone) => (stone.spot.x + 1000 * stone.spot.y) as u32,
            Play::Pass(_) => Action::PASS.index(),
        };
        let stones: Vec<_> = game
            .position()
            .stones()
            .iter()
            .map(|stone| (stone.spot.x, stone.spot.y, player_index(stone.color)))
            .collect();
        Ok(serde_json::json!({"stones": stones, "action": action}))
    }

    /// Optional rendering facts for input-design previews. These are not NN
    /// inputs: group membership, exact adjacency edges and liberty-center spans.
    pub fn viewer_group_geometry(&self, ply: usize) -> Result<serde_json::Value, String> {
        let game = self.positions.get(ply).ok_or("ply beyond record")?;
        let position = game.position();
        let stones = position.stones();
        let mut groups = Vec::new();
        for color in [Color::Black, Color::White] {
            for members in position.groups(color) {
                let mut connections = Vec::new();
                for (i, &a) in members.iter().enumerate() {
                    for &b in &members[i + 1..] {
                        if game.board().adjacent(stones[a].spot, stones[b].spot) {
                            connections.push([a, b]);
                        }
                    }
                }
                let spans = position.liberty_spans(&members);
                let liberty_area =
                    crate::liberty_area::in_stone_discs(&spans, game.board().stone_radius()) as f32;
                let spans: Vec<_> = spans.iter().map(|s| [s.y, s.left, s.right]).collect();
                groups.push(serde_json::json!({
                    "player": player_index(color),
                    "size_feature": crate::features::count_feature(members.len()),
                    "liberty_area_stones": liberty_area,
                    "members": members,
                    "connections": connections,
                    "liberty_spans": spans,
                }));
            }
        }
        Ok(serde_json::Value::Array(groups))
    }

    pub fn position(&self, ply: usize) -> Result<ReplayPosition, String> {
        let game = self
            .positions
            .get(ply)
            .ok_or("ply is beyond the SGF record")?;
        if game.is_finished() {
            return Err("selected position is terminal".into());
        }
        Ok(ReplayPosition {
            game: game.clone(),
            policy: self.policies.get(ply).cloned().flatten(),
            final_targets: self.final_targets.clone(),
            outcome: self.black_outcome.map(|value| {
                if game.on_move() == Color::Black {
                    value
                } else {
                    -value
                }
            }),
        })
    }
}

pub fn load_position(text: &str, ply: usize) -> Result<ReplayPosition, String> {
    ReplayGame::load(text)?.position(ply)
}

pub fn player_index(color: Color) -> u32 {
    u32::from(color == Color::White)
}
