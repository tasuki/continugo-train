use crate::{
    action::{Action, Proposals},
    inference::{Evaluation, Evaluator, LeafEstimate},
};
use continugo_analysis::SmallEyeAnalysis;
use continugo_rules::{Color, Game, PreparedGame, territory};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub mod rollout;
pub mod trace;
mod useless_move;
use crate::score_utility::{UtilityConfig, UtilityContext};
use rollout::{RolloutConfig, RolloutStats};
use trace::{Event, Frame, Recorder, Selection};

pub(crate) const SMALL_EYE_PENALTY_POINTS: f64 = 0.5;

struct RootEyes<'a> {
    analysis: SmallEyeAnalysis<'a>,
    estimate: LeafEstimate,
}

impl<'a> RootEyes<'a> {
    fn new(game: &'a Game, estimate: LeafEstimate, utility: UtilityConfig) -> Option<Self> {
        (utility.static_score_utility_factor > 0.0 || utility.dynamic_score_utility_factor > 0.0)
            .then(|| Self {
                analysis: SmallEyeAnalysis::new(game.position()),
                estimate,
            })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SearchConfig {
    pub simulations: u32,
    /// Self-play move sampling schedule; evaluation always uses maximum visits.
    pub chosen_move_temperature_early: f64,
    pub chosen_move_temperature: f64,
    /// Half-life in individual moves on a 19x19 board, scaled by board width.
    pub chosen_move_temperature_halflife: f64,
    pub cpuct: f64,
    pub widening: f64,
    pub widening_exponent: f64,
    pub proposal_attempts: usize,
    /// Neural placement proposal mixture: uniform legal exploration vs policy.
    pub independent_exploration: f64,
    /// Per-search coarse-cell overrides; None uses runtime defaults (32 + 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_cells: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exploration_cells: Option<usize>,
    #[serde(flatten)]
    pub utility: UtilityConfig,
    /// Maximum root-only useless move penalty, in board points; zero disables it.
    pub useless_move_penalty_points: f64,
    /// Explicit unguided bootstrap guidance; never enabled for neural search.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bootstrap_avoid_eyes: bool,
    /// Experimental cold-start evaluation; None retains the normal leaf evaluator.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rollout: Option<RolloutConfig>,
}

/// Shared self-play/evaluation/human-play parameters. Historical tuning values
/// remain caller-supplied; the useless move penalty defaults to 5 board points.
#[derive(clap::Args, Clone, Debug)]
pub struct SearchParameters {
    #[arg(long)]
    pub cpuct: f64,
    #[arg(long)]
    pub widening: f64,
    #[arg(long)]
    pub widening_exponent: f64,
    #[arg(long)]
    pub proposal_attempts: usize,
    #[arg(long)]
    pub independent_exploration: f64,
    #[command(flatten)]
    pub utility: UtilityConfig,
    #[arg(long, default_value_t = 5.0)]
    pub useless_move_penalty_points: f64,
}

impl SearchParameters {
    /// Evaluation/diagnostic workers select maximum visits, so temperatures here
    /// are neutral placeholders, not playing defaults. Self-play supplies its schedule.
    pub fn config(&self, simulations: u32) -> SearchConfig {
        SearchConfig {
            simulations,
            chosen_move_temperature_early: 0.0,
            chosen_move_temperature: 0.0,
            chosen_move_temperature_halflife: 1.0,
            cpuct: self.cpuct,
            widening: self.widening,
            widening_exponent: self.widening_exponent,
            proposal_attempts: self.proposal_attempts,
            independent_exploration: self.independent_exploration,
            top_cells: Some(crate::inference::DEFAULT_TOP_CELLS),
            exploration_cells: Some(crate::inference::DEFAULT_EXPLORATION_CELLS),
            utility: self.utility,
            useless_move_penalty_points: self.useless_move_penalty_points,
            bootstrap_avoid_eyes: false,
            rollout: None,
        }
    }
}

// Test fixture only: production configurations must be supplied by a caller.
#[cfg(test)]
impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            simulations: 32,
            chosen_move_temperature_early: 0.75,
            chosen_move_temperature: 0.15,
            chosen_move_temperature_halflife: 19.0,
            cpuct: 1.5,
            widening: 2.0,
            widening_exponent: 0.5,
            proposal_attempts: 128,
            independent_exploration: 0.25,
            top_cells: None,
            exploration_cells: None,
            utility: UtilityConfig::default(),
            useless_move_penalty_points: 0.0,
            bootstrap_avoid_eyes: false,
            rollout: None,
        }
    }
}

impl SearchConfig {
    pub fn move_temperature(&self, moves_played: usize, board_size: i32) -> f64 {
        let halflives = moves_played as f64 / self.chosen_move_temperature_halflife * 19.0
            / f64::from(board_size);
        let early_weight = 0.5_f64.powf(halflives);
        self.chosen_move_temperature * (1.0 - early_weight)
            + self.chosen_move_temperature_early * early_weight
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.top_cells == Some(0) {
            return Err("top cells must be positive".into());
        }
        if !self.chosen_move_temperature_early.is_finite()
            || self.chosen_move_temperature_early < 0.0
            || !self.chosen_move_temperature.is_finite()
            || self.chosen_move_temperature < 0.0
            || !self.chosen_move_temperature_halflife.is_finite()
            || self.chosen_move_temperature_halflife <= 0.0
        {
            return Err(
                "move temperatures must be finite and nonnegative, with positive finite half-life"
                    .into(),
            );
        }
        if !self.useless_move_penalty_points.is_finite() || self.useless_move_penalty_points < 0.0 {
            return Err("useless move penalty must be finite and nonnegative".into());
        }
        self.utility.validate()?;
        if let Some(rollout) = &self.rollout {
            rollout.validate()?;
            if self.bootstrap_avoid_eyes {
                return Err(
                    "bootstrap eye guidance cannot be combined with rollout evaluation".into(),
                );
            }
        }
        if self.simulations == 0
            || !self.cpuct.is_finite()
            || self.cpuct <= 0.0
            || !self.widening.is_finite()
            || self.widening <= 0.0
            || !self.widening_exponent.is_finite()
            || !(0.0..1.0).contains(&self.widening_exponent)
            || self.widening_exponent == 0.0
            || self.proposal_attempts == 0
            || !self.independent_exploration.is_finite()
            || !(0.0..=1.0).contains(&self.independent_exploration)
            || self.independent_exploration == 0.0
        {
            return Err("Search needs positive simulations, cpuct, widening, proposal attempts, 0 < exponent < 1, and 0 < independent_exploration <= 1".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Visit {
    pub action: Action,
    pub visits: u32,
}

#[derive(Debug)]
pub struct SearchResult {
    pub policy: Vec<Visit>,
    pub rollout_stats: RolloutStats,
}

impl SearchResult {
    /// Evaluation play: maximum visits, with random tie breaks.
    pub fn best(&self, rng: &mut impl Rng) -> Action {
        self.policy
            .iter()
            .max_by_key(|visit| (visit.visits, rng.random::<u64>()))
            .expect("nonempty search policy")
            .action
    }

    /// Sample proportional to visits^(1/temperature), without changing targets.
    /// Zero temperature selects maximum visits with random tie breaks.
    pub fn sample(&self, temperature: f64, rng: &mut impl Rng) -> Action {
        assert!(temperature.is_finite() && temperature >= 0.0);
        if temperature == 0.0 {
            return self.best(rng);
        }
        // Preserve the exact integer sampler (and RNG behavior) for legacy T=1.
        if temperature == 1.0 {
            let total: u32 = self.policy.iter().map(|entry| entry.visits).sum();
            let mut ticket = rng.random_range(0..total);
            for entry in &self.policy {
                if ticket < entry.visits {
                    return entry.action;
                }
                ticket -= entry.visits;
            }
            unreachable!("nonempty search policy")
        }
        let max_visits = self
            .policy
            .iter()
            .map(|entry| entry.visits)
            .max()
            .expect("nonempty search policy");
        assert!(max_visits > 0);
        // Normalize before exponentiation to avoid overflow at low temperatures.
        let weight = |entry: &Visit| {
            (f64::from(entry.visits) / f64::from(max_visits)).powf(1.0 / temperature)
        };
        let total: f64 = self.policy.iter().map(weight).sum();
        let mut ticket = rng.random_range(0.0..total);
        let mut last_positive = None;
        for entry in &self.policy {
            let mass = weight(entry);
            if mass > 0.0 {
                last_positive = Some(entry.action);
            }
            if ticket < mass {
                return entry.action;
            }
            ticket -= mass;
        }
        last_positive.expect("positive sampling mass")
    }
}

/// Internal search evidence, not an additional network output. Only observed
/// terminal jigos contribute a shared penalty; neural estimates remain scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct SearchValue {
    value: f64,
    jigo_penalty: f64,
}

impl From<f64> for SearchValue {
    fn from(value: f64) -> Self {
        Self {
            value,
            jigo_penalty: 0.0,
        }
    }
}

impl SearchValue {
    fn flipped(self) -> Self {
        Self {
            value: -self.value - 2.0 * self.jigo_penalty,
            ..self
        }
    }
}

struct Edge {
    action: Action,
    child: Node,
}

struct Node {
    game: Game,
    visits: u32,
    // Always from this node's side-to-move perspective, not its parent's.
    value_sum: f64,
    jigo_penalty_sum: f64,
    value_visits: u32,
    // Direct leaf evidence is retained separately when child aggregates change.
    direct_value_sum: SearchValue,
    direct_value_visits: u32,
    // Exact utility of a terminal child, available without inventing visit counts.
    // A winning pass never suppresses higher-scoring continuations.
    terminal_value: Option<SearchValue>,
    proposals: Proposals,
    prepared: OnceLock<PreparedGame>,
    children: Vec<Edge>,
    neural: Option<SampledPolicy>,
    // Placement importance p(a)/q(a); pass keeps its separate policy stratum.
    importance: f64,
    is_root: bool,
    root_noise: bool,
    // Fixed Black-relative reference, inherited by every descendant.
    score_center_black: f64,
    useless_move_penalty: Option<useless_move::UselessMovePenalty>,
    // Cached on insertion; never backed up into value evidence.
    useless_move_cost: f64,
}

impl Node {
    fn new(game: Game, rng: &mut impl Rng) -> Self {
        Self {
            game,
            visits: 0,
            value_sum: 0.0,
            jigo_penalty_sum: 0.0,
            value_visits: 0,
            direct_value_sum: SearchValue::default(),
            direct_value_visits: 0,
            terminal_value: None,
            proposals: Proposals::new(rng),
            prepared: OnceLock::new(),
            children: Vec::new(),
            neural: None,
            importance: 0.0,
            is_root: false,
            root_noise: false,
            score_center_black: 0.0,
            useless_move_penalty: None,
            useless_move_cost: 0.0,
        }
    }

    fn utility_context(&self, config: &SearchConfig) -> UtilityContext {
        UtilityContext {
            config: config.utility,
            board_size: f64::from(self.game.board().size()),
            center_black: self.score_center_black,
        }
    }

    fn child(&self, game: Game, rng: &mut impl Rng) -> Self {
        let mut child = Self::new(game, rng);
        child.score_center_black = self.score_center_black;
        child
    }

    fn evaluate_neural(
        &mut self,
        evaluator: &mut dyn Evaluator,
        config: &SearchConfig,
        rng: &mut impl Rng,
    ) -> Result<(f64, LeafEstimate), String> {
        let seed = rng.random();
        let evaluation = evaluator.evaluate_search(
            &self.game,
            seed,
            self.is_root && self.root_noise,
            config.top_cells,
            config.exploration_cells,
        )?;
        if self.is_root {
            let size = f64::from(self.game.board().size());
            // No reused tree: initialize once from the already-requested root critic.
            self.score_center_black = config.utility.center(
                color_sign(self.game.on_move()) * evaluation.score * size.powi(2),
                size,
            );
        }
        let estimate = LeafEstimate {
            value: evaluation.value,
            score: evaluation.score,
            score_stdev: evaluation.score_stdev,
        };
        let context = self.utility_context(config);
        let value = estimate.utility(context, color_sign(self.game.on_move()))?;
        // Older bundles did not export ownership; only ownership-capable
        // exports opt into this additional root preference.
        if self.is_root
            && config.useless_move_penalty_points > 0.0
            && let Some(ownership) = evaluation.ownership.as_ref()
        {
            let mut penalty = useless_move::UselessMovePenalty::with_schema(
                &self.game,
                ownership,
                config.useless_move_penalty_points,
                1.0,
                evaluation.feature_schema,
            )?;
            penalty.convert_score_costs(estimate, context, color_sign(self.game.on_move()));
            self.useless_move_penalty = Some(penalty);
        }
        self.neural = Some(SampledPolicy::new(evaluation, config, rng)?);
        Ok((value, estimate))
    }

    #[cfg(test)]
    fn simulate_neural(
        &mut self,
        evaluator: &mut dyn Evaluator,
        config: &SearchConfig,
        rng: &mut impl Rng,
        stats: &mut RolloutStats,
        eyes: Option<&mut RootEyes<'_>>,
    ) -> Result<Option<SearchValue>, String> {
        self.simulate_neural_recorded(evaluator, config, rng, stats, eyes, &mut Recorder(None))
    }

    fn simulate_neural_recorded(
        &mut self,
        evaluator: &mut dyn Evaluator,
        config: &SearchConfig,
        rng: &mut impl Rng,
        stats: &mut RolloutStats,
        eyes: Option<&mut RootEyes<'_>>,
        trace: &mut Recorder,
    ) -> Result<Option<SearchValue>, String> {
        debug_assert!(eyes.is_none() || self.is_root);
        let ply = self.game.record().len();
        if self.game.is_finished() {
            let value = terminal_search_value(&self.game, self.utility_context(config));
            trace.emit(|| Frame {
                ply,
                event: Event::Leaf {
                    visits: self.visits + 1,
                    terminal: true,
                    estimate: None,
                    utility: Some(value.value),
                },
            });
            return Ok(self.update_estimate(Some(value)));
        }
        let pass_added = self.children.is_empty();
        self.expand_pass(config, rng)?;
        if pass_added {
            trace.emit(|| Frame {
                ply,
                event: Event::PassAdded {
                    terminal_q: self.children[0]
                        .child
                        .terminal_value
                        .map(|v| v.flipped().value),
                },
            });
        }
        if self.visits == 0 {
            let mut estimate = None;
            let value = if let Some(rollout) = &config.rollout {
                rollout::evaluate(
                    &self.game,
                    rollout,
                    config.proposal_attempts,
                    self.utility_context(config),
                    rng,
                    stats,
                )
            } else {
                let leaf = evaluator.estimate(&self.game)?;
                estimate = Some(leaf);
                Some(
                    leaf.utility(
                        self.utility_context(config),
                        color_sign(self.game.on_move()),
                    )?
                    .into(),
                )
            };
            trace.emit(|| Frame {
                ply,
                event: Event::Leaf {
                    visits: 1,
                    terminal: false,
                    estimate,
                    utility: value.map(|v| v.value),
                },
            });
            return Ok(self.update_estimate(value));
        }
        // Most new leaves are never expanded: skip cell selection and exact
        // scoring for value queries. Materialize policy on a subsequent visit.
        if self.neural.is_none() {
            self.evaluate_neural(evaluator, config, rng)?;
            trace.emit(|| self.policy_frame());
        }
        let policy = self.neural.as_mut().expect("evaluated before expansion");
        let queued = policy.candidates.len();
        let placements = self.children.len() - 1;
        let limit = (config.widening * f64::from(self.visits).powf(config.widening_exponent)).ceil()
            as usize;
        if placements < limit
            && let Some((action, importance)) = policy.candidates.pop()
        {
            let game = self
                .prepared
                .get_or_init(|| self.game.prepare())
                .play(action.spot().unwrap())?;
            let ownership = self.useless_move_penalty.as_ref();
            let mover = self.game.on_move();
            let cost = if let Some(eyes) = eyes
                && game.position().stones().len() == self.game.position().stones().len() + 1
                && eyes.analysis.fills_small_eye(mover, action.spot().unwrap())
            {
                self.utility_context(config).point_cost(
                    eyes.estimate.score,
                    eyes.estimate.score_stdev,
                    ownership.map_or(0.0, |p| p.points_at(action)) + SMALL_EYE_PENALTY_POINTS,
                    color_sign(mover),
                )
            } else {
                ownership.map_or(0.0, |p| p.utility(action))
            };
            let mut child = self.child(game, rng);
            child.importance = importance;
            child.useless_move_cost = cost;
            self.children.push(Edge { action, child });
            trace.emit(|| Frame {
                ply,
                event: Event::Descend {
                    action: action.index(),
                    child_visits: 0,
                    parent_visits: self.visits,
                    placements,
                    widening_limit: limit,
                    queued,
                    cost,
                    reason: Selection::Widen { importance },
                },
            });
            // A newly proposed action always gets a real evaluation, even if the
            // network undervalues it. This preserves independent exploration.
            let value = self
                .children
                .last_mut()
                .unwrap()
                .child
                .simulate_neural_recorded(evaluator, config, rng, stats, None, trace)?
                .map(SearchValue::flipped);
            return Ok(self.backup_recorded(value, trace));
        }
        let placement_weight: f64 = self
            .children
            .iter()
            .skip(1)
            .map(|edge| edge.child.importance)
            .sum();
        let exploration = config.cpuct * f64::from(self.visits).sqrt();
        let pass = policy.pass;
        let placement = policy.placement;
        let prior = |index: usize, edge: &Edge| {
            if index == 0 {
                pass
            } else if placement_weight > 0.0 {
                placement * edge.child.importance / placement_weight
            } else {
                placement / placements as f64
            }
        };
        let bonus = |prior, visits| exploration * prior / (1.0 + f64::from(visits));
        let (best, score, _) = self
            .children
            .iter()
            .enumerate()
            .map(|(index, edge)| {
                let score = edge.child.opponent_mean() - edge.child.useless_move_cost
                    + bonus(prior(index, edge), edge.child.visits);
                (index, score, rng.random::<u64>())
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))
            .unwrap();
        trace.emit(|| {
            let edge = &self.children[best];
            let prior = prior(best, edge);
            Frame {
                ply,
                event: Event::Descend {
                    action: edge.action.index(),
                    child_visits: edge.child.visits,
                    parent_visits: self.visits,
                    placements,
                    widening_limit: limit,
                    queued,
                    cost: edge.child.useless_move_cost,
                    reason: Selection::Puct {
                        q: edge.child.opponent_mean(),
                        prior,
                        u: bonus(prior, edge.child.visits),
                        score,
                    },
                },
            }
        });
        let value = self.children[best]
            .child
            .simulate_neural_recorded(evaluator, config, rng, stats, None, trace)?
            .map(SearchValue::flipped);
        Ok(self.backup_recorded(value, trace))
    }

    fn policy_frame(&self) -> Frame {
        let policy = self.neural.as_ref().unwrap();
        Frame {
            ply: self.game.record().len(),
            event: Event::Policy {
                pass_prior: policy.pass,
                queued: policy.candidates.len(),
            },
        }
    }

    fn backup_recorded(
        &mut self,
        value: Option<SearchValue>,
        trace: &mut Recorder,
    ) -> Option<SearchValue> {
        let value = self.backup_children(value);
        trace.emit(|| Frame {
            ply: self.game.record().len(),
            event: Event::Backup {
                visits: self.visits,
                value_visits: self.value_visits,
                mean: self.mean(),
            },
        });
        value
    }

    /// Pass is an ordinary action. Only a terminal pass has a known utility;
    /// nonterminal passes never assume a cooperative reply. Exact information
    /// changes Q, not visit counts or which alternatives may be explored.
    fn expand_pass(&mut self, config: &SearchConfig, rng: &mut impl Rng) -> Result<(), String> {
        if self.children.is_empty() {
            let next = self.game.pass()?;
            let terminal = next
                .is_finished()
                .then(|| terminal_search_value(&next, self.utility_context(config)));
            let mut child = self.child(next, rng);
            child.terminal_value = terminal;
            self.children.push(Edge {
                action: Action::PASS,
                child,
            });
        }
        Ok(())
    }

    fn update_estimate(&mut self, value: Option<SearchValue>) -> Option<SearchValue> {
        self.visits += 1;
        if let Some(value) = value {
            self.value_sum += value.value;
            self.jigo_penalty_sum += value.jigo_penalty;
            self.value_visits += 1;
            self.direct_value_sum.value += value.value;
            self.direct_value_sum.jigo_penalty += value.jigo_penalty;
            self.direct_value_visits += 1;
        }
        value
    }

    /// Rebuild from CURRENT child values, rather than accumulating stale leaf
    /// returns. Adapted from KataGo's downweightBadChildrenAndNormalizeWeight:
    /// pinned 3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9, exponent 0.5,
    /// Student-t(3) CDF and precision 1.5*sqrt(weight). No visit pruning.
    /// We normalize back to the number of known returns, keeping real visits
    /// (selection, widening and policy targets) distinct from backup weights.
    fn backup_children(&mut self, value: Option<SearchValue>) -> Option<SearchValue> {
        self.visits += 1;
        let total: f64 = self
            .children
            .iter()
            .map(|e| f64::from(e.child.value_visits))
            .sum();
        self.value_visits = self.direct_value_visits + total as u32;
        self.value_sum = self.direct_value_sum.value;
        self.jigo_penalty_sum = self.direct_value_sum.jigo_penalty;
        if total > 0.0 {
            let simple = self
                .children
                .iter()
                .filter(|e| e.child.value_visits > 0)
                .map(|e| e.child.opponent_mean() * f64::from(e.child.value_visits))
                .sum::<f64>()
                / total;
            let mut weight_sum = 0.0;
            let mut weighted = SearchValue::default();
            for edge in &self.children {
                let child = &edge.child;
                if child.value_visits == 0 {
                    continue;
                }
                let n = f64::from(child.value_visits);
                let stdev = (1e-8 + 1.0 / (1.5 * n.sqrt())).sqrt();
                let z = (child.opponent_mean() - simple) / stdev;
                // Closed-form Student-t CDF for three degrees of freedom.
                let x = z / 3.0_f64.sqrt();
                let cdf = 0.5 + (x.atan() + x / (1.0 + x * x)) / std::f64::consts::PI;
                let weight = n * (cdf + 0.0001).sqrt();
                weight_sum += weight;
                weighted.value += weight * child.opponent_mean();
                weighted.jigo_penalty += weight * child.jigo_penalty_sum / n;
            }
            let scale = total / weight_sum;
            self.value_sum += weighted.value * scale;
            self.jigo_penalty_sum += weighted.jigo_penalty * scale;
        }
        // Preserve the leaf-return/unknown protocol. Ancestors rebuild from
        // these updated statistics, not by adding this returned scalar.
        // Unknown rollouts do not become observed draws (or extra evidence).
        value
    }

    fn mean(&self) -> f64 {
        if let Some(value) = self.terminal_value {
            return value.value;
        }
        if self.value_visits == 0 {
            0.0 // Explicit lack of evidence, not an observed draw.
        } else {
            self.value_sum / f64::from(self.value_visits)
        }
    }

    fn opponent_mean(&self) -> f64 {
        if let Some(value) = self.terminal_value {
            value.flipped().value
        } else if self.value_visits == 0 {
            0.0
        } else {
            -self.mean() - 2.0 * self.jigo_penalty_sum / f64::from(self.value_visits)
        }
    }

    fn simulate(
        &mut self,
        config: &SearchConfig,
        rng: &mut impl Rng,
        stats: &mut RolloutStats,
    ) -> Option<SearchValue> {
        if self.game.is_finished() {
            let value = terminal_search_value(&self.game, self.utility_context(config));
            return self.update_estimate(Some(value));
        }
        self.expand_pass(config, rng).expect("unfinished game");
        if self.visits == 0 {
            let value = config.rollout.as_ref().map_or(Some(0.0.into()), |rollout| {
                rollout::evaluate(
                    &self.game,
                    rollout,
                    config.proposal_attempts,
                    self.utility_context(config),
                    rng,
                    stats,
                )
            });
            return self.update_estimate(value);
        }
        let placement_limit = (config.widening
            * f64::from(self.visits).powf(config.widening_exponent))
        .ceil() as usize;
        let candidate = if self.children.len() - 1 < placement_limit {
            let prepared = self.prepared.get_or_init(|| self.game.prepare());
            if config.bootstrap_avoid_eyes {
                self.proposals
                    .bootstrap_legal(&self.game, prepared, config.proposal_attempts)
            } else {
                self.proposals.legal(prepared, config.proposal_attempts)
            }
        } else {
            None
        };
        if let Some((action, game)) = candidate {
            // At most one new coordinate per simulation. Rejected coordinates
            // consume proposal work, but never become actions in the tree.
            self.children.push(Edge {
                action,
                child: self.child(game, rng),
            });
        }
        // Uniform prior conditional on the admitted candidates (including pass).
        // This is a baseline, not a full-million-action neural policy.
        let exploration = config.cpuct * f64::from(self.visits).sqrt() / self.children.len() as f64;
        let best = self
            .children
            .iter()
            .enumerate()
            .map(|(index, edge)| {
                let score =
                    edge.child.opponent_mean() + exploration / (1.0 + f64::from(edge.child.visits));
                (index, score, rng.random::<u64>())
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))
            .unwrap()
            .0;
        let value = self.children[best]
            .child
            .simulate(config, rng, stats)
            .map(SearchValue::flipped);
        self.backup_children(value)
    }
}

/// Importance-corrected sampled-action priors. Pass is enumerated exactly;
/// placements are sampled from q = epsilon*uniform + (1-epsilon)*policy.
/// Rescaling the placement stratum preserves its full-domain mass, avoiding
/// both double-counting policy-guided proposals and making pass dominate a tiny
/// candidate set merely because individual coordinates have tiny probability.
struct SampledPolicy {
    pass: f64,
    placement: f64,
    candidates: Vec<(Action, f64)>,
}

impl SampledPolicy {
    fn new(
        evaluation: Evaluation,
        config: &SearchConfig,
        rng: &mut impl Rng,
    ) -> Result<Self, String> {
        let count = crate::action::COORDINATE_ACTIONS as usize;
        if evaluation.logits.len() != count + 1
            || evaluation.legal.len() != count
            || !evaluation.value.is_finite()
            || !(-1.0..=1.0).contains(&evaluation.value)
            // Score means are linear, unbounded net board-area predictions.
            // Unlike outcome, neither predictions nor komi-adjusted scores
            // are restricted to [-1, 1].
            || !evaluation.score.is_finite()
            || !evaluation.logits[count].is_finite()
        {
            return Err(format!(
                "invalid neural evaluation: logits_len={} (expected {}), legal_len={} (expected {}), value={:?}, score={:?}, pass_logit={:?}",
                evaluation.logits.len(),
                count + 1,
                evaluation.legal.len(),
                count,
                evaluation.value,
                evaluation.score,
                evaluation.logits.get(count),
            ));
        }
        let mut actions = Vec::new();
        let mut weights = Vec::new();
        let mut maximum = f64::from(evaluation.logits[count]);
        for (index, &legal) in evaluation.legal.iter().enumerate() {
            if legal > 1 {
                return Err("invalid neural legality mask".into());
            }
            if legal == 1 {
                let logit = f64::from(evaluation.logits[index]);
                if !logit.is_finite() {
                    return Err("nonfinite legal neural logit".into());
                }
                maximum = maximum.max(logit);
                actions.push(Action::from_index(index as u32).unwrap());
                weights.push(logit);
            }
        }
        if actions.is_empty() {
            return Ok(Self {
                pass: 1.0,
                placement: 0.0,
                candidates: Vec::new(),
            });
        }
        // Placement-conditional softmax separately avoids underflow if pass is huge.
        let coordinate_max = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for weight in &mut weights {
            *weight = (*weight - coordinate_max).exp();
        }
        let sum: f64 = weights.iter().sum();
        let placement_mass = (coordinate_max - maximum).exp() * sum;
        let pass_mass = (f64::from(evaluation.logits[count]) - maximum).exp();
        let total = pass_mass + placement_mass;
        let mut cdf = Vec::with_capacity(actions.len());
        let mut importance = Vec::with_capacity(actions.len());
        let mut cumulative = 0.0;
        for weight in weights {
            let conditional = weight / sum;
            let q = config.independent_exploration / actions.len() as f64
                + (1.0 - config.independent_exploration) * conditional;
            cumulative += q;
            cdf.push(cumulative);
            importance.push(conditional / q);
        }
        let limit = (config.widening
            * (f64::from(config.simulations) + 1.0).powf(config.widening_exponent))
        .ceil() as usize;
        let mut candidates = Vec::new();
        // IID draws, merging duplicates with multiplicity. Rejecting duplicates
        // would change q and invalidate the p/q importance correction.
        for _ in 0..limit.min(count) {
            let ticket = rng.random::<f64>() * cumulative;
            let index = cdf
                .partition_point(|&boundary| boundary <= ticket)
                .min(actions.len() - 1);
            let action = actions[index];
            if let Some((_, weight)) = candidates
                .iter_mut()
                .find(|(existing, _)| *existing == action)
            {
                *weight += importance[index];
            } else {
                candidates.push((action, importance[index]));
            }
        }
        candidates.reverse();
        Ok(Self {
            pass: pass_mass / total,
            placement: placement_mass / total,
            candidates,
        })
    }
}

pub fn search_neural(
    game: &Game,
    config: &SearchConfig,
    evaluator: &mut dyn Evaluator,
    rng: &mut impl Rng,
) -> Result<SearchResult, String> {
    search_neural_selfplay(game, config, evaluator, rng, false)
}

/// The self-play caller alone opts expensive policy-training roots into noise.
/// Ordinary search (arena, browser, diagnostics) always uses the noise-free API.
pub(crate) fn search_neural_selfplay(
    game: &Game,
    config: &SearchConfig,
    evaluator: &mut dyn Evaluator,
    rng: &mut impl Rng,
    root_noise: bool,
) -> Result<SearchResult, String> {
    search_neural_impl(
        game,
        config,
        evaluator,
        rng,
        root_noise,
        &mut Recorder(None),
    )
}

/// Rerun a single position and record the actual search, including optional self-play root noise.
pub fn trace_neural_search(
    game: &Game,
    config: &SearchConfig,
    evaluator: &mut dyn Evaluator,
    rng: &mut impl Rng,
    root_noise: bool,
) -> Result<(SearchResult, Vec<Frame>), String> {
    let mut trace = Recorder(Some(Vec::new()));
    let result = search_neural_impl(game, config, evaluator, rng, root_noise, &mut trace)?;
    Ok((result, trace.0.unwrap()))
}

fn search_neural_impl(
    game: &Game,
    config: &SearchConfig,
    evaluator: &mut dyn Evaluator,
    rng: &mut impl Rng,
    root_noise: bool,
    trace: &mut Recorder,
) -> Result<SearchResult, String> {
    config.validate()?;
    if game.is_finished() {
        return Err("Cannot search a finished game".into());
    }
    if config.bootstrap_avoid_eyes {
        return Err("bootstrap eye guidance is forbidden in neural search".into());
    }
    let mut root = Node::new(game.clone(), rng);
    root.is_root = true;
    root.root_noise = root_noise;
    let (value, estimate) = root.evaluate_neural(evaluator, config, rng)?;
    // The immutable input lets us share one pocket cache across root expansions.
    let mut eyes = RootEyes::new(game, estimate, config.utility);
    // In rollout mode the root critic sets the common score reference, but
    // supplies no return evidence; subsequent values come only from playouts.
    root.update_estimate(config.rollout.is_none().then_some(value.into()));
    let mut rollout_stats = RolloutStats::default();
    trace.emit(|| Frame {
        ply: game.record().len(),
        event: Event::Root {
            estimate,
            utility: value,
            center_black: root.score_center_black,
        },
    });
    trace.emit(|| root.policy_frame());
    for simulation in 1..=config.simulations {
        trace.emit(|| Frame {
            ply: game.record().len(),
            event: Event::Start { simulation },
        });
        root.simulate_neural_recorded(
            evaluator,
            config,
            rng,
            &mut rollout_stats,
            eyes.as_mut(),
            trace,
        )?;
    }
    Ok(SearchResult {
        rollout_stats,
        policy: root
            .children
            .into_iter()
            .map(|edge| Visit {
                action: edge.action,
                visits: edge.child.visits,
            })
            .collect(),
    })
}

pub fn color_sign(color: Color) -> f64 {
    match color {
        Color::Black => 1.0,
        Color::White => -1.0,
    }
}

/// The caller must only use this as a target for naturally completed games.
pub fn black_outcome(game: &Game) -> f64 {
    assert!(
        game.is_finished(),
        "authoritative outcome requires natural completion"
    );
    match game.result() {
        territory::Outcome::Draw => 0.0,
        territory::Outcome::Win(color, _) => color_sign(color),
    }
}

/// Authoritative terminal heads and actual jigo flag, in side-to-move perspective.
fn terminal_estimate(game: &Game) -> (LeafEstimate, bool) {
    assert!(
        game.is_finished(),
        "terminal utility requires natural completion"
    );
    let areas = territory::areas(game.position().stones());
    let outcome = match territory::result_with_komi(game.board(), areas, game.komi()) {
        territory::Outcome::Draw => 0.0,
        territory::Outcome::Win(color, _) => color_sign(color),
    };
    let sign = color_sign(game.on_move());
    (
        LeafEstimate {
            value: if outcome == 0.0 { -1.0 } else { sign * outcome },
            score: sign * crate::targets::game_score(game, areas),
            score_stdev: 0.0,
        },
        outcome == 0.0,
    )
}

fn terminal_search_value(game: &Game, context: UtilityContext) -> SearchValue {
    let (estimate, jigo) = terminal_estimate(game);
    SearchValue {
        value: estimate
            .utility(context, color_sign(game.on_move()))
            .expect("valid utility context"),
        jigo_penalty: if jigo {
            context.config.win_loss_utility_factor
        } else {
            0.0
        },
    }
}

/// Terminal, neural and rollout estimates share the same objective.
#[cfg(test)]
fn terminal_utility(game: &Game, context: UtilityContext) -> f64 {
    terminal_estimate(game)
        .0
        .utility(context, color_sign(game.on_move()))
        .expect("valid terminal estimate and utility context")
}

pub fn search(
    game: &Game,
    config: &SearchConfig,
    rng: &mut impl Rng,
) -> Result<SearchResult, String> {
    config.validate()?;
    if game.is_finished() {
        return Err("Cannot search a finished game".into());
    }
    let mut root = Node::new(game.clone(), rng);
    root.update_estimate(None); // Structural root visit, not outcome evidence.
    let mut rollout_stats = RolloutStats::default();
    for _ in 0..config.simulations {
        root.simulate(config, rng, &mut rollout_stats);
    }
    Ok(SearchResult {
        rollout_stats,
        policy: root
            .children
            .into_iter()
            .map(|edge| Visit {
                action: edge.action,
                visits: edge.child.visits,
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use continugo_rules::Spot;
    use rand::{SeedableRng, rngs::StdRng};

    // Pure-static/outcome controls, not a legacy production objective.
    fn control(weight: f64, size: f64) -> UtilityContext {
        UtilityContext::new(
            UtilityConfig {
                win_loss_utility_factor: 1.0 - weight,
                static_score_utility_factor: weight,
                dynamic_score_utility_factor: 0.0,
                ..Default::default()
            },
            size,
            0.0,
        )
    }

    #[test]
    fn temperature_schedule_scales_by_board_width_and_is_configurable() {
        let mut config = SearchConfig::default();
        for size in [9, 13, 19] {
            for (halflives, expected) in [(0, 0.75), (1, 0.45), (2, 0.30), (3, 0.225)] {
                assert!(
                    (config.move_temperature(halflives * size as usize, size) - expected).abs()
                        < 1e-12
                );
            }
            assert!((config.move_temperature(10000, size) - 0.15).abs() < 1e-12);
        }
        config.chosen_move_temperature_early = 1.0;
        config.chosen_move_temperature = 1.0;
        assert_eq!(config.move_temperature(100, 9), 1.0);
        config.chosen_move_temperature_early = 0.9;
        config.chosen_move_temperature = 0.1;
        config.chosen_move_temperature_halflife = 38.0;
        assert!((config.move_temperature(18, 9) - 0.5).abs() < 1e-12);
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let invalid = SearchConfig {
                chosen_move_temperature: bad,
                ..Default::default()
            };
            assert!(invalid.validate().is_err());
            let invalid = SearchConfig {
                chosen_move_temperature_early: bad,
                ..Default::default()
            };
            assert!(invalid.validate().is_err());
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let invalid = SearchConfig {
                chosen_move_temperature_halflife: bad,
                ..Default::default()
            };
            assert!(invalid.validate().is_err());
        }
    }

    #[test]
    fn temperature_sampling_matches_visit_powers_without_mutating_targets() {
        let result = SearchResult {
            policy: vec![
                Visit {
                    action: Action::PASS,
                    visits: 80,
                },
                Visit {
                    action: Action::from_index(500_500).unwrap(),
                    visits: 20,
                },
                Visit {
                    action: Action::from_index(600_600).unwrap(),
                    visits: 0,
                },
            ],
            rollout_stats: RolloutStats::default(),
        };
        for (temperature, expected) in [(1.0, 0.8), (0.5, 16.0 / 17.0), (0.0, 1.0), (1e-300, 1.0)] {
            let mut rng = StdRng::seed_from_u64(7);
            let mut passes = 0;
            for _ in 0..20000 {
                let action = result.sample(temperature, &mut rng);
                assert_ne!(action, result.policy[2].action);
                passes += usize::from(action == Action::PASS);
            }
            assert!((passes as f64 / 20000.0 - expected).abs() < 0.015);
        }
        assert_eq!(
            result.policy.iter().map(|v| v.visits).collect::<Vec<_>>(),
            vec![80, 20, 0]
        );
    }

    #[test]
    fn counts_are_conserved_and_candidates_are_legal_unique_and_widened() {
        let game = Game::default();
        let config = SearchConfig::default();
        let result = search(&game, &config, &mut StdRng::seed_from_u64(7)).unwrap();
        assert_eq!(
            result.policy.iter().map(|v| v.visits).sum::<u32>(),
            config.simulations
        );
        assert!(result.policy.len() > 2);
        assert!(
            result.policy.len()
                <= 1 + (config.widening
                    * f64::from(config.simulations).powf(config.widening_exponent))
                .ceil() as usize
        );
        for (index, entry) in result.policy.iter().enumerate() {
            assert!(entry.action.apply(&game).is_ok());
            assert!(
                !result.policy[..index]
                    .iter()
                    .any(|other| other.action == entry.action)
            );
        }
    }

    #[test]
    fn terminal_values_and_backup_have_the_correct_perspective() {
        let game = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .pass()
            .unwrap();
        let mut rng = StdRng::seed_from_u64(8);
        let mut terminal = Node::new(game.pass().unwrap(), &mut rng);
        // Black passes; White is to move in the finished Black win.
        assert_eq!(
            terminal
                .simulate(
                    &SearchConfig::default(),
                    &mut rng,
                    &mut RolloutStats::default()
                )
                .map(|v| v.value),
            Some(
                terminal_search_value(
                    &terminal.game,
                    terminal.utility_context(&SearchConfig::default())
                )
                .value
            )
        );
        let config = SearchConfig {
            simulations: 32,
            ..SearchConfig::default()
        };
        let result = search(&game, &config, &mut rng).unwrap();
        let pass = result
            .policy
            .iter()
            .find(|entry| entry.action == Action::PASS)
            .unwrap();
        assert!(
            pass.visits > config.simulations / 2,
            "search should favor the immediate win"
        );
        assert!(search(&terminal.game, &config, &mut rng).is_err());
    }

    #[test]
    fn root_center_is_initialized_once_and_shared_across_perspectives() {
        struct Scored;
        impl Evaluator for Scored {
            fn evaluate(&mut self, game: &Game) -> Result<Evaluation, String> {
                let mut e = FixedEvaluator { calls: 0 }.evaluate(game)?;
                e.score = 0.25;
                e.score_stdev = 0.1;
                Ok(e)
            }
            fn model_id(&self) -> &str {
                "scored"
            }
        }
        let config = SearchConfig::default();
        let mut rng = StdRng::seed_from_u64(72);
        for size in [9, 13, 19] {
            let game = Game::new(continugo_rules::Board::new(size).unwrap());
            for game in [game.clone(), game.pass().unwrap()] {
                let mut root = Node::new(game, &mut rng);
                root.is_root = true;
                root.evaluate_neural(&mut Scored, &config, &mut rng)
                    .unwrap();
                let points = 0.25 * f64::from(size).powi(2);
                let expected = color_sign(root.game.on_move())
                    * config.utility.center(points, f64::from(size));
                assert_eq!(root.score_center_black, expected);
                root.expand_pass(&config, &mut rng).unwrap();
                let child = &mut root.children[0].child;
                assert_eq!(child.score_center_black, expected);
                if !child.game.is_finished() {
                    child
                        .evaluate_neural(&mut Scored, &config, &mut rng)
                        .unwrap();
                    // Its own critic has the opposite color perspective, but
                    // must not move/recompute the common Black-relative center.
                    assert_eq!(child.score_center_black, expected);
                } else {
                    assert_eq!(
                        child.terminal_value,
                        Some(terminal_search_value(
                            &child.game,
                            child.utility_context(&config)
                        ))
                    );
                }
            }
        }
    }

    #[test]
    fn nonzero_center_jigo_flips_only_score_not_shared_outcome_penalty() {
        let game = Game::default().pass().unwrap().pass().unwrap();
        let context = UtilityContext::new(
            UtilityConfig::default(),
            f64::from(game.board().size()),
            50.0,
        );
        let value = terminal_search_value(&game, context);
        let opposite = value.flipped();
        assert_eq!(value.jigo_penalty, 1.0);
        assert!((value.value + opposite.value + 2.0).abs() < 1e-12);
        assert!((value.flipped().flipped().value - value.value).abs() < 1e-12);
    }

    #[test]
    fn root_noise_never_reaches_descendants_or_ordinary_search() {
        struct Tracking {
            base: FixedEvaluator,
            noisy: usize,
            root: Game,
        }
        impl Evaluator for Tracking {
            fn evaluate(&mut self, game: &Game) -> Result<Evaluation, String> {
                let mut evaluation = self.base.evaluate(game)?;
                for index in [500_500, 700_700] {
                    if Action::from_index(index as u32)
                        .unwrap()
                        .apply(game)
                        .is_err()
                    {
                        evaluation.legal[index] = 0;
                        evaluation.logits[index] = f32::NEG_INFINITY;
                    }
                }
                Ok(evaluation)
            }
            fn evaluate_noisy_root(&mut self, game: &Game, _: u64) -> Result<Evaluation, String> {
                assert_eq!(*game, self.root);
                self.noisy += 1;
                self.evaluate(game)
            }
            fn evaluate_search(
                &mut self,
                game: &Game,
                seed: u64,
                root_noise: bool,
                top_cells: Option<usize>,
                exploration_cells: Option<usize>,
            ) -> Result<Evaluation, String> {
                // The selected search tier applies to descendants too.
                assert_eq!(top_cells, Some(32));
                assert_eq!(exploration_cells, Some(8));
                if root_noise {
                    self.evaluate_noisy_root(game, seed)
                } else {
                    self.evaluate_seeded(game, seed)
                }
            }
            fn model_id(&self) -> &str {
                "tracking"
            }
        }
        let game = Game::new(continugo_rules::Board::new(9).unwrap());
        let config = SearchConfig {
            simulations: 8,
            top_cells: Some(32),
            exploration_cells: Some(8),
            ..SearchConfig::default()
        };
        let mut evaluator = Tracking {
            base: FixedEvaluator { calls: 0 },
            noisy: 0,
            root: game.clone(),
        };
        let mut rng = StdRng::seed_from_u64(42);
        search_neural_selfplay(&game, &config, &mut evaluator, &mut rng, true).unwrap();
        assert_eq!(evaluator.noisy, 1);
        assert!(evaluator.base.calls > 1);
        search_neural(&game, &config, &mut evaluator, &mut rng).unwrap();
        search_neural_selfplay(&game, &config, &mut evaluator, &mut rng, false).unwrap();
        assert_eq!(evaluator.noisy, 1);
    }

    struct FixedEvaluator {
        calls: usize,
    }

    impl Evaluator for FixedEvaluator {
        fn evaluate(&mut self, _: &Game) -> Result<Evaluation, String> {
            self.calls += 1;
            let count = crate::action::COORDINATE_ACTIONS as usize;
            let mut logits = vec![f32::NEG_INFINITY; count + 1];
            let mut legal = vec![0; count];
            logits[500_500] = 0.0;
            logits[700_700] = -100.0;
            logits[count] = -10.0;
            legal[500_500] = 1;
            legal[700_700] = 1;
            Ok(Evaluation {
                value: 0.75,
                score: 0.0,
                score_stdev: 0.0,
                ownership: None,
                feature_schema: 7,
                logits,
                legal,
            })
        }
        fn model_id(&self) -> &str {
            "test"
        }
    }

    struct Owned(FixedEvaluator);
    impl Evaluator for Owned {
        fn evaluate(&mut self, game: &Game) -> Result<Evaluation, String> {
            let mut e = self.0.evaluate(game)?;
            e.ownership = Some(std::sync::Arc::new(vec![-1.0; 54 * 54]));
            Ok(e)
        }
        fn model_id(&self) -> &str {
            "owned-test"
        }
    }

    #[test]
    fn useless_move_cost_is_root_only_cached_and_never_backed_up() {
        let mut rng = StdRng::seed_from_u64(41);
        let config = SearchConfig {
            useless_move_penalty_points: 0.5,
            ..SearchConfig::default()
        };
        let mut evaluator = Owned(FixedEvaluator { calls: 0 });
        let mut root = Node::new(Game::default(), &mut rng);
        root.is_root = true;
        let (initial, _) = root
            .evaluate_neural(&mut evaluator, &config, &mut rng)
            .unwrap();
        root.update_estimate(Some(initial.into()));
        root.simulate_neural(
            &mut evaluator,
            &config,
            &mut rng,
            &mut RolloutStats::default(),
            None,
        )
        .unwrap();
        assert_eq!(root.children.len(), 2);
        assert_eq!(root.children[0].child.useless_move_cost, 0.0);
        let child = &mut root.children[1].child;
        assert!(child.useless_move_cost > 0.0);
        assert_eq!(
            child.useless_move_cost,
            UtilityContext::new(config.utility, f64::from(child.game.board().size()), 0.0)
                .point_cost(0.0, 0.0, 0.5, 1.0)
        );
        assert!((root.value_sum - (initial - child.mean())).abs() < 1e-12);
        child
            .evaluate_neural(&mut evaluator, &config, &mut rng)
            .unwrap();
        assert!(child.useless_move_penalty.is_none());
        // Old bundles retain their policy/value and do not require re-export.
        let mut missing = Node::new(Game::default(), &mut rng);
        missing.is_root = true;
        let (value, _) = missing
            .evaluate_neural(&mut FixedEvaluator { calls: 0 }, &config, &mut rng)
            .unwrap();
        assert_eq!(value, initial);
        assert!(missing.useless_move_penalty.is_none());
        assert!(missing.neural.is_some());
    }

    #[test]
    fn small_eye_surcharge_stacks_in_points_at_neural_root_only() {
        use continugo_rules::{Board, Spot};
        let mut game = Game::new(Board::new(19).unwrap());
        for (i, (x, y)) in [(534, 543), (481, 549), (446, 500), (481, 451), (534, 457)]
            .into_iter()
            .enumerate()
        {
            game = game.play(Spot { x, y }).unwrap();
            game = if i == 0 {
                game.play(Spot { x: 566, y: 500 }).unwrap()
            } else {
                game.pass().unwrap()
            };
        }
        let eye = Action::from_index(500_500).unwrap();
        let ordinary = Action::from_index(700_700).unwrap();
        assert!(continugo_analysis::fills_small_eye(
            game.position(),
            Color::Black,
            eye.spot().unwrap()
        ));
        let config = SearchConfig {
            useless_move_penalty_points: 5.0,
            ..SearchConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(41);
        for (is_root, owned, eye_points, ordinary_points) in [
            (true, true, 5.5, 5.0),
            (true, false, 0.5, 0.0),
            (false, true, 0.0, 0.0),
        ] {
            let mut plain = FixedEvaluator { calls: 0 };
            let mut with_ownership = Owned(FixedEvaluator { calls: 0 });
            let evaluator: &mut dyn Evaluator = if owned {
                &mut with_ownership
            } else {
                &mut plain
            };
            let mut node = Node::new(game.clone(), &mut rng);
            node.is_root = is_root;
            let (value, estimate) = node.evaluate_neural(evaluator, &config, &mut rng).unwrap();
            node.neural.as_mut().unwrap().candidates = vec![(ordinary, 1.0), (eye, 1.0)];
            node.update_estimate(Some(value.into()));
            let mut eyes = is_root.then(|| RootEyes::new(&game, estimate, config.utility).unwrap());
            for _ in 0..2 {
                node.simulate_neural(
                    evaluator,
                    &config,
                    &mut rng,
                    &mut RolloutStats::default(),
                    eyes.as_mut(),
                )
                .unwrap();
            }
            let context = node.utility_context(&config);
            assert_eq!(node.children.len(), 3);
            for (edge, (action, points)) in node.children.iter().zip([
                (Action::PASS, 0.0),
                (eye, eye_points),
                (ordinary, ordinary_points),
            ]) {
                assert_eq!(edge.action, action);
                assert_eq!(
                    edge.child.useless_move_cost,
                    context.point_cost(0.0, 0.0, points, 1.0)
                );
            }
        }
    }

    #[test]
    fn root_selection_subtracts_useless_move_cost_without_changing_priors() {
        for penalized in [false, true] {
            let mut rng = StdRng::seed_from_u64(42);
            let config = SearchConfig {
                widening: 0.01,
                ..SearchConfig::default()
            };
            let mut root = Node::new(Game::default(), &mut rng);
            root.expand_pass(&config, &mut rng).unwrap();
            let action = Action::from_index(500_500).unwrap();
            let child = Node::new(action.apply(&root.game).unwrap(), &mut rng);
            root.children.push(Edge { action, child });
            root.neural = Some(SampledPolicy {
                pass: 0.5,
                placement: 0.5,
                candidates: vec![],
            });
            root.visits = 2;
            for edge in &mut root.children {
                edge.child.visits = 1;
                edge.child.value_visits = 1;
                edge.child.neural = Some(SampledPolicy {
                    pass: 1.0,
                    placement: 0.0,
                    candidates: vec![],
                });
            }
            root.children[1].child.importance = 1.0;
            root.children[1].child.value_sum = -0.001; // Slightly better than pass.
            root.children[1].child.useless_move_cost = if penalized { 0.002 } else { 0.0 };
            root.simulate_neural(
                &mut FixedEvaluator { calls: 0 },
                &config,
                &mut rng,
                &mut RolloutStats::default(),
                None,
            )
            .unwrap();
            assert_eq!(root.children[0].child.visits, if penalized { 2 } else { 1 });
            assert_eq!(root.children[1].child.visits, if penalized { 1 } else { 2 });
        }
    }

    #[test]
    fn value_weighted_backup_reduces_bad_reply_dilution_without_taking_a_maximum() {
        let mut rng = StdRng::seed_from_u64(71);
        let mut node = Node::new(Game::default(), &mut rng);
        node.update_estimate(Some(0.0.into()));
        for (index, visits, value) in [(0, 15, 1.3), (1, 9, -1.2)] {
            let mut child = node.child(node.game.pass().unwrap(), &mut rng);
            for _ in 0..visits {
                child.update_estimate(Some(value.into()));
            }
            node.children.push(Edge {
                action: Action::from_index(index).unwrap(),
                child,
            });
        }
        let raw = (-15.0 * 1.3 + 9.0 * 1.2) / 25.0;
        node.backup_children(Some(0.0.into()));
        assert!(node.mean() > raw + 0.3);
        assert!(node.mean() < 1.2); // Not minimax over noisy children.
        assert_eq!(node.value_visits, 25);
        assert_eq!(node.children[0].child.visits, 15);
        assert_eq!(node.children[1].child.visits, 9);
        assert_eq!(node.direct_value_visits, 1);
    }

    #[test]
    fn recorded_g69_discovered_capture_is_not_outvoted_by_bad_white_replies() {
        // Frozen child35-seed3 from the eye-filling investigation. These are
        // historical LINEAR utilities, not new critic predictions. Reweighting
        // this fixed frontier isolates backups from candidate/RNG changes.
        let evidence = [
            (10, 0.5568959763674066),
            (1, 1.4364520040154458),
            (1, 1.4489336490631104),
            (1, 1.6192210391163826),
            (1, 1.6126263415813447),
            (1, 1.6162733498215676),
            (1, 1.4482921522855758),
            (1, 1.611287765800953),
            (1, 1.6172751426696776),
            (1, 1.6267786526679993),
            (1, 1.446828834116459),
            (1, 1.611943266093731),
            (1, 1.626103813648224),
            (1, 1.6128556272387504),
            (1, 1.6140508806705476),
            (1, 1.6173198843002319),
            (9, -0.8846541763014265),
        ];
        let mut rng = StdRng::seed_from_u64(74);
        let mut white = Node::new(Game::default().pass().unwrap(), &mut rng);
        let direct_black =
            0.5 * (1.0 - 2.0 * 0.015510976314544678) + 0.5 * 25.800621531903744 / 100.0;
        white.update_estimate(Some((-direct_black).into()));
        let mut raw = direct_black;
        for (index, (visits, black_value)) in evidence.into_iter().enumerate() {
            let mut child = white.child(white.game.pass().unwrap(), &mut rng);
            for _ in 0..visits {
                child.update_estimate(Some(black_value.into()));
            }
            raw += f64::from(visits) * black_value;
            white.children.push(Edge {
                action: Action::from_index(index as u32).unwrap(),
                child,
            });
        }
        white.backup_children(Some(0.0.into()));
        assert_eq!(white.value_visits, 35);
        assert!((raw / 35.0 - 0.6224801917541771).abs() < 1e-12);
        assert!((white.opponent_mean() - 0.2702449647072157).abs() < 1e-12);
        let safe_pass = 0.5654897419022578;
        assert!(raw / 35.0 > safe_pass);
        assert!(white.opponent_mean() < safe_pass);
    }

    #[test]
    fn weighted_backup_replaces_old_child_evidence_and_propagates_current_values() {
        let mut rng = StdRng::seed_from_u64(72);
        let mut parent = Node::new(Game::default(), &mut rng);
        let mut child = parent.child(parent.game.pass().unwrap(), &mut rng);
        child.update_estimate(Some(1.0.into()));
        parent.children.push(Edge {
            action: Action::PASS,
            child,
        });
        parent.backup_children(Some((-1.0).into()));
        assert_eq!(parent.mean(), -1.0);
        parent.children[0]
            .child
            .update_estimate(Some((-1.0).into()));
        parent.backup_children(Some(1.0.into()));
        assert_eq!(parent.mean(), 0.0);
        assert_eq!(parent.value_visits, 2);
        assert_eq!(parent.direct_value_visits, 0);
        // Unknown playouts increase structural visits, not evidence weight.
        assert_eq!(parent.backup_children(None), None);
        assert_eq!(parent.value_visits, 2);
        assert_eq!(parent.mean(), 0.0);
    }

    #[test]
    fn weighted_backup_keeps_jigo_penalty_under_both_perspective_flips() {
        let mut rng = StdRng::seed_from_u64(73);
        let mut node = Node::new(Game::default(), &mut rng);
        for (index, value) in [
            SearchValue {
                value: -0.8,
                jigo_penalty: 1.0,
            },
            0.6.into(),
        ]
        .into_iter()
        .enumerate()
        {
            let mut child = node.child(node.game.pass().unwrap(), &mut rng);
            child.update_estimate(Some(value));
            node.children.push(Edge {
                action: Action::from_index(index as u32).unwrap(),
                child,
            });
        }
        node.backup_children(Some(0.0.into()));
        let mean = SearchValue {
            value: node.mean(),
            jigo_penalty: node.jigo_penalty_sum / f64::from(node.value_visits),
        };
        assert!((node.opponent_mean() - mean.flipped().value).abs() < 1e-12);
        assert!((mean.flipped().flipped().value - mean.value).abs() < 1e-12);
        // Jigo is worse for the chooser (-1.2) than the scalar reply (-0.6).
        assert!(node.mean() > -0.9);
        assert!(mean.jigo_penalty > 0.0 && mean.jigo_penalty < 0.5);
    }

    #[test]
    fn neural_backup_explores_low_prior_moves_and_does_not_evaluate_terminal_nodes() {
        let config = SearchConfig {
            simulations: 2,
            widening: 100.0,
            independent_exploration: 1.0,
            ..SearchConfig::default()
        };
        let mut evaluator = FixedEvaluator { calls: 0 };
        let mut rng = StdRng::seed_from_u64(7);
        let mut root = Node::new(Game::default(), &mut rng);
        let (value, _) = root
            .evaluate_neural(&mut evaluator, &config, &mut rng)
            .unwrap();
        root.update_estimate(Some(value.into()));
        for _ in 0..2 {
            root.simulate_neural(
                &mut evaluator,
                &config,
                &mut rng,
                &mut RolloutStats::default(),
                None,
            )
            .unwrap();
        }
        assert_eq!(root.visits, 3);
        let expected = -LeafEstimate {
            value: 0.75,
            score: 0.0,
            score_stdev: 0.0,
        }
        .utility(
            root.utility_context(&config),
            color_sign(root.game.on_move()),
        )
        .unwrap();
        assert!((root.value_sum - expected).abs() < 1e-12); // Equal children retain equal weights.
        assert_eq!(evaluator.calls, 3);
        assert_eq!(root.children.iter().map(|e| e.child.visits).sum::<u32>(), 2);
        assert!(
            root.children
                .iter()
                .any(|e| e.action.index() == 700_700 && e.child.visits == 1)
        );
        let finished = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .pass()
            .unwrap()
            .pass()
            .unwrap();
        let mut terminal = Node::new(finished, &mut rng);
        assert_eq!(
            terminal
                .simulate_neural(
                    &mut evaluator,
                    &config,
                    &mut rng,
                    &mut RolloutStats::default(),
                    None,
                )
                .unwrap()
                .map(|v| v.value),
            Some(terminal_search_value(&terminal.game, terminal.utility_context(&config)).value)
        );
        assert_eq!(evaluator.calls, 3);
    }

    #[test]
    fn sampled_priors_preserve_pass_mass_and_merge_iid_duplicate_draws() {
        let count = crate::action::COORDINATE_ACTIONS as usize;
        let evaluation = Evaluation {
            value: 0.0,
            score: 0.0,
            score_stdev: 0.0,
            ownership: None,
            feature_schema: 7,
            logits: vec![0.0; count + 1],
            legal: vec![1; count],
        };
        let policy = SampledPolicy::new(
            evaluation,
            &SearchConfig::default(),
            &mut StdRng::seed_from_u64(0),
        )
        .unwrap();
        assert!((policy.pass - 1.0 / (count + 1) as f64).abs() < 1e-12);
        assert!((policy.pass + policy.placement - 1.0).abs() < 1e-12);
        assert!(policy.candidates.len() < 20); // Never retain a million-element policy in a node.
        let mut evaluation = FixedEvaluator { calls: 0 }
            .evaluate(&Game::default())
            .unwrap();
        evaluation.logits[700_700] = 0.0;
        evaluation.logits[count] = 2.0_f32.ln(); // pass mass 2 / (1+1+2) = 1/2.
        let config = SearchConfig {
            independent_exploration: 1.0,
            ..SearchConfig::default()
        };
        let policy =
            SampledPolicy::new(evaluation, &config, &mut StdRng::seed_from_u64(0)).unwrap();
        assert!((policy.pass - 0.5).abs() < 1e-7);
        let draws = (config.widening
            * (f64::from(config.simulations) + 1.0).powf(config.widening_exponent))
        .ceil();
        assert_eq!(policy.candidates.len(), 2);
        assert!((policy.candidates.iter().map(|(_, w)| w).sum::<f64>() - draws).abs() < 1e-12);
    }

    #[test]
    fn sampled_priors_accept_unbounded_score_means_but_reject_invalid_outputs() {
        let config = SearchConfig::default();
        let mut rng = StdRng::seed_from_u64(0);
        // cg12 round 33, seed 12104913: a valid linear score mean tripped
        // the obsolete bounded-head validation.
        for score in [-3.0, -1.0068011283874512, -1.0001, 1.0001, 3.0] {
            let mut evaluation = FixedEvaluator { calls: 0 }
                .evaluate(&Game::default())
                .unwrap();
            evaluation.score = score;
            assert!(
                SampledPolicy::new(evaluation, &config, &mut rng).is_ok(),
                "score={score}"
            );
        }
        for score in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut evaluation = FixedEvaluator { calls: 0 }
                .evaluate(&Game::default())
                .unwrap();
            evaluation.score = score;
            let error = SampledPolicy::new(evaluation, &config, &mut rng)
                .err()
                .unwrap();
            assert!(error.contains("score="), "{error}");
        }
        for value in [-1.0001, 1.0001, f64::NAN, f64::INFINITY] {
            let mut evaluation = FixedEvaluator { calls: 0 }
                .evaluate(&Game::default())
                .unwrap();
            evaluation.value = value;
            assert!(SampledPolicy::new(evaluation, &config, &mut rng).is_err());
        }
    }

    #[test]
    #[should_panic(expected = "authoritative outcome requires natural completion")]
    fn unfinished_positions_cannot_be_used_as_authoritative_outcomes() {
        black_outcome(&Game::default());
    }

    struct MisleadingEvaluator {
        pass_logit: f32,
        policy_calls: usize,
        value_calls: usize,
        forbid_value: bool,
    }

    impl Evaluator for MisleadingEvaluator {
        fn evaluate(&mut self, game: &Game) -> Result<Evaluation, String> {
            self.policy_calls += 1;
            let count = crate::action::COORDINATE_ACTIONS as usize;
            let mut logits = vec![f32::NEG_INFINITY; count + 1];
            let mut legal = vec![0; count];
            let prepared = game.prepare();
            for index in [200_200, 500_500, 700_700] {
                if prepared
                    .play(Action::from_index(index).unwrap().spot().unwrap())
                    .is_ok()
                {
                    logits[index as usize] = 0.0;
                    legal[index as usize] = 1;
                }
            }
            logits[count] = self.pass_logit;
            Ok(Evaluation {
                feature_schema: 7,
                ownership: None,
                logits,
                legal,
                value: -0.99,
                score: 0.0,
                score_stdev: 0.0,
            })
        }
        fn estimate(&mut self, _: &Game) -> Result<LeafEstimate, String> {
            self.value_calls += 1;
            if self.forbid_value {
                return Err("cold-start search must not use neural leaf values".into());
            }
            Ok(LeafEstimate {
                value: -0.99,
                score: 0.0,
                score_stdev: 0.0,
            })
        }
        fn model_id(&self) -> &str {
            "misleading-test"
        }
    }

    fn misleading(pass_logit: f32) -> MisleadingEvaluator {
        MisleadingEvaluator {
            pass_logit,
            policy_calls: 0,
            value_calls: 0,
            forbid_value: false,
        }
    }

    #[test]
    fn trace_counts_first_visits_and_revisits_without_changing_search() {
        let game = Game::default().play(Spot { x: 500, y: 500 }).unwrap();
        let config = SearchConfig {
            simulations: 20,
            ..Default::default()
        };
        let mut plain_rng = StdRng::seed_from_u64(42);
        let mut trace_rng = plain_rng.clone();
        let mut plain_eval = misleading(3.0);
        let mut trace_eval = misleading(3.0);
        let plain = search_neural(&game, &config, &mut plain_eval, &mut plain_rng).unwrap();
        let (traced, frames) =
            trace_neural_search(&game, &config, &mut trace_eval, &mut trace_rng, false).unwrap();
        let policy = |result: SearchResult| {
            result
                .policy
                .into_iter()
                .map(|v| (v.action, v.visits))
                .collect::<Vec<_>>()
        };
        assert_eq!(policy(plain), policy(traced));
        assert_eq!(plain_rng.random::<u64>(), trace_rng.random::<u64>());
        assert_eq!(plain_eval.policy_calls, trace_eval.policy_calls);
        assert_eq!(plain_eval.value_calls, trace_eval.value_calls);

        let mut path = Vec::new();
        let mut visits = std::collections::HashMap::<Vec<u32>, u32>::new();
        let mut first = 0;
        let mut revisits = 0;
        let mut root_backups = 0;
        for frame in frames {
            let depth = frame.ply - game.record().len();
            assert!(depth <= path.len());
            path.truncate(depth);
            match frame.event {
                Event::Descend {
                    action,
                    child_visits,
                    ..
                } => {
                    path.push(action);
                    let n = visits.entry(path.clone()).or_default();
                    assert_eq!(*n, child_visits);
                    *n += 1;
                    if child_visits == 0 {
                        first += 1;
                    } else {
                        revisits += 1;
                    }
                }
                Event::Backup { visits, .. } if depth == 0 => {
                    root_backups += 1;
                    assert_eq!(visits, root_backups + 1);
                }
                _ => {}
            }
        }
        assert!(first > 0 && revisits > 0);
        assert_eq!(root_backups, config.simulations);
    }

    #[test]
    fn winning_pass_does_not_suppress_placement_exploration() {
        let game = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .pass()
            .unwrap();
        let mut evaluator = misleading(-80.0);
        let result = search_neural(
            &game,
            &SearchConfig {
                simulations: 4,
                ..SearchConfig::default()
            },
            &mut evaluator,
            &mut StdRng::seed_from_u64(8),
        )
        .unwrap();
        assert!(result.policy.len() > 1);
        assert!(
            result
                .policy
                .iter()
                .any(|v| v.action != Action::PASS && v.visits > 0)
        );
        assert_eq!(result.policy.iter().map(|v| v.visits).sum::<u32>(), 4);
        assert!(evaluator.value_calls > 0);
    }

    #[test]
    fn higher_expected_score_beats_a_guaranteed_smaller_win_in_both_searches() {
        let game = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .play(Spot { x: 900, y: 900 })
            .unwrap()
            .play(Spot { x: 350, y: 350 })
            .unwrap()
            .pass()
            .unwrap();
        let config = SearchConfig {
            cpuct: 0.001,
            widening: 0.01,
            utility: control(1.0, 9.0).config,
            ..Default::default()
        };
        for neural in [false, true] {
            let mut rng = StdRng::seed_from_u64(8);
            let mut root = Node::new(game.clone(), &mut rng);
            root.expand_pass(&config, &mut rng).unwrap();
            let pass_score = -root.children[0].child.mean();
            assert!(pass_score > 0.0);
            let action = Action::from_index(100_100).unwrap();
            let mut child = Node::new(action.apply(&game).unwrap(), &mut rng);
            child.importance = 1.0;
            // This continuation has already received one real score estimate.
            child.update_estimate(Some((-(pass_score + 0.5)).into()));
            child.neural = Some(SampledPolicy {
                pass: 1.0,
                placement: 0.0,
                candidates: Vec::new(),
            });
            root.children.push(Edge { action, child });
            root.update_estimate(Some(0.0.into()));
            root.neural = Some(SampledPolicy {
                pass: 0.999,
                placement: 0.001,
                candidates: Vec::new(),
            });
            let mut stats = RolloutStats::default();
            if neural {
                root.simulate_neural(
                    &mut FixedEvaluator { calls: 0 },
                    &config,
                    &mut rng,
                    &mut stats,
                    None,
                )
                .unwrap();
            } else {
                root.simulate(&config, &mut rng, &mut stats);
            }
            assert_eq!(
                root.children[0].child.visits, 0,
                "a guaranteed win must not override higher score"
            );
            assert_eq!(root.children[1].child.visits, 2);
        }
    }

    #[test]
    fn pass_allowing_an_immediate_winning_reply_remains_searchable() {
        let game = Game::default().play(Spot { x: 500, y: 500 }).unwrap();
        let mut evaluator = misleading(80.0);
        let result = search_neural(
            &game,
            &SearchConfig {
                simulations: 32,
                ..SearchConfig::default()
            },
            &mut evaluator,
            &mut StdRng::seed_from_u64(8),
        )
        .unwrap();
        assert_eq!(result.policy.iter().map(|v| v.visits).sum::<u32>(), 32);
        assert!(
            result
                .policy
                .iter()
                .find(|v| v.action == Action::PASS)
                .unwrap()
                .visits
                > 0
        );
        assert!(
            result
                .policy
                .iter()
                .any(|v| v.action != Action::PASS && v.visits > 0)
        );
    }

    #[test]
    fn losing_pass_beats_a_worse_continuation_in_both_searches() {
        let first_pass = Game::default()
            .pass()
            .unwrap()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .play(Spot { x: 900, y: 900 })
            .unwrap()
            .pass()
            .unwrap();
        let second_pass = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .play(Spot { x: 900, y: 900 })
            .unwrap()
            .pass()
            .unwrap();
        let config = SearchConfig {
            cpuct: 0.01,
            widening: 0.01,
            ..SearchConfig::default()
        };
        for game in [first_pass, second_pass] {
            let after_pass = game.pass().unwrap();
            let terminal = if after_pass.is_finished() {
                after_pass
            } else {
                after_pass.pass().unwrap()
            };
            let pass_value = color_sign(game.on_move())
                * color_sign(terminal.on_move())
                * terminal_utility(
                    &terminal,
                    UtilityContext::new(config.utility, f64::from(game.board().size()), 0.0),
                );
            // Both choices lose. Score distinguishes preserving the position
            // from a continuation estimated to lose the entire board.
            let whole_board_loss = -LeafEstimate {
                value: 1.0,
                score: 1.0,
                score_stdev: 0.0,
            }
            .utility(
                UtilityContext::new(config.utility, f64::from(game.board().size()), 0.0),
                color_sign(game.on_move()),
            )
            .unwrap();
            assert!(pass_value > whole_board_loss && pass_value < 0.0);
            for neural in [false, true] {
                let mut rng = StdRng::seed_from_u64(8);
                let mut root = Node::new(game.clone(), &mut rng);
                root.expand_pass(&config, &mut rng).unwrap();
                let action = Action::from_index(100_100).unwrap();
                let mut child = Node::new(action.apply(&game).unwrap(), &mut rng);
                child.importance = 1.0;
                child.update_estimate(Some((-whole_board_loss).into()));
                root.children.push(Edge { action, child });
                root.update_estimate(Some((-1.0).into()));
                root.neural = Some(SampledPolicy {
                    pass: 0.5,
                    placement: 0.5,
                    candidates: Vec::new(),
                });
                let mut evaluator = misleading(0.0);
                evaluator.forbid_value = true;
                let mut stats = RolloutStats::default();
                for _ in 0..2 {
                    let backed = if neural {
                        root.simulate_neural(&mut evaluator, &config, &mut rng, &mut stats, None)
                            .unwrap()
                    } else {
                        root.simulate(&config, &mut rng, &mut stats)
                    };
                    assert_eq!(backed.map(|v| v.value), Some(pass_value));
                }
                assert_eq!(root.children[0].action, Action::PASS);
                assert_eq!(root.children[0].child.visits, 2);
                assert_eq!(root.children[1].child.visits, 1);
                assert_eq!(evaluator.policy_calls, 0);
                assert_eq!(evaluator.value_calls, 0);
            }
        }
    }

    #[test]
    fn rollout_mode_uses_policy_but_never_neural_leaf_values() {
        let mut evaluator = misleading(0.0);
        evaluator.forbid_value = true;
        let config = SearchConfig {
            simulations: 16,
            widening: 0.5,
            utility: UtilityConfig::outcome_only(),
            rollout: Some(RolloutConfig {
                playouts: 2,
                max_moves: 2,
                pass_probability: 1.0,
            }),
            ..SearchConfig::default()
        };
        let result = search_neural(
            &Game::default(),
            &config,
            &mut evaluator,
            &mut StdRng::seed_from_u64(8),
        )
        .unwrap();
        assert!(evaluator.policy_calls > 0);
        assert_eq!(evaluator.value_calls, 0);
        assert!(result.rollout_stats.completed > 0);
        assert_eq!(result.policy.iter().map(|v| v.visits).sum::<u32>(), 16);
    }

    #[test]
    fn leading_on_the_board_does_not_prove_a_win_if_opponent_can_reply() {
        let game = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .pass()
            .unwrap()
            .play(Spot { x: 700, y: 700 })
            .unwrap()
            .pass()
            .unwrap()
            .play(Spot { x: 200, y: 200 })
            .unwrap()
            .play(Spot { x: 800, y: 200 })
            .unwrap();
        let pass = game.pass().unwrap();
        assert!(!pass.is_finished());
        assert_eq!(black_outcome(&pass.pass().unwrap()), 1.0);
        let mut node = Node::new(game, &mut StdRng::seed_from_u64(8));
        node.expand_pass(&SearchConfig::default(), &mut StdRng::seed_from_u64(8))
            .unwrap();
        assert_eq!(
            node.children[0].child.terminal_value, None,
            "the opponent is not obliged to cooperate by passing"
        );
    }

    #[test]
    fn unknown_rollouts_do_not_dilute_completed_value_evidence() {
        let mut node = Node::new(Game::default(), &mut StdRng::seed_from_u64(8));
        node.update_estimate(None);
        node.update_estimate(Some(1.0.into()));
        assert_eq!(node.visits, 2);
        assert_eq!(node.value_visits, 1);
        assert_eq!(node.mean(), 1.0);
    }

    #[test]
    fn bootstrap_guidance_does_not_force_winning_pass_or_enter_neural_search() {
        let game = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .pass()
            .unwrap();
        let config = SearchConfig {
            bootstrap_avoid_eyes: true,
            ..SearchConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(8);
        let result = search(&game, &config, &mut rng).unwrap();
        assert!(result.policy.len() > 1);
        assert!(result.policy.iter().any(|v| v.action != Action::PASS));
        assert_eq!(
            result.policy.iter().map(|v| v.visits).sum::<u32>(),
            config.simulations
        );
        let mut evaluator = FixedEvaluator { calls: 0 };
        assert!(search_neural(&game, &config, &mut evaluator, &mut rng).is_err());
        assert_eq!(evaluator.calls, 0);
    }

    #[test]
    fn bounded_utility_prefers_narrow_losses_and_preserves_a_common_center() {
        let context = UtilityContext::new(UtilityConfig::default(), 19.0, 80.0);
        let narrow = LeafEstimate {
            value: -1.0,
            score: -0.1,
            score_stdev: 0.0,
        };
        let wide = LeafEstimate {
            score: -0.9,
            ..narrow
        };
        assert!(narrow.utility(context, 1.0).unwrap() > wide.utility(context, 1.0).unwrap());
        for value in [-1.0, 0.0, 1.0] {
            for score in [-1.0, 0.0, 1.0] {
                let estimate = LeafEstimate {
                    value,
                    score,
                    score_stdev: 0.3,
                };
                let opposite = LeafEstimate {
                    value: -value,
                    score: -score,
                    ..estimate
                };
                let u = estimate.utility(context, 1.0).unwrap();
                assert!(u.abs() <= 1.4);
                assert!((u + opposite.utility(context, -1.0).unwrap()).abs() < 1e-12);
                assert_eq!(estimate.utility(control(0.0, 19.0), 1.0).unwrap(), value);
            }
        }
        let mut rng = StdRng::seed_from_u64(42);
        let mut root = Node::new(Game::default(), &mut rng);
        root.score_center_black = 23.0;
        let child = root.child(root.game.pass().unwrap(), &mut rng);
        assert_eq!(child.score_center_black, 23.0);
        let config = SearchConfig::default();
        assert_eq!(
            child.utility_context(&config).center_black,
            root.utility_context(&config).center_black
        );
    }

    #[test]
    fn terminal_pass_has_exact_score_without_invented_visits_or_win_bonus() {
        let game = Game::default()
            .play(Spot { x: 500, y: 500 })
            .unwrap()
            .play(Spot { x: 900, y: 900 })
            .unwrap()
            .play(Spot { x: 350, y: 350 })
            .unwrap()
            .pass()
            .unwrap();
        let terminal = game.pass().unwrap();
        assert_eq!(black_outcome(&terminal), 1.0);
        let mut rng = StdRng::seed_from_u64(7);
        let mut node = Node::new(game, &mut rng);
        let config = SearchConfig {
            utility: control(1.0, 9.0).config,
            ..Default::default()
        };
        node.expand_pass(&config, &mut rng).unwrap();
        let u = terminal_utility(&terminal, control(1.0, f64::from(terminal.board().size())));
        assert_eq!(
            node.children[0].child.terminal_value.map(|v| v.value),
            Some(u)
        );
        assert_eq!(node.children[0].child.visits, 0);
        assert_eq!(node.children[0].child.value_visits, 0);
        assert_eq!(node.children[0].child.mean(), u);
        assert!(u < 0.0);
        assert_eq!(
            terminal_utility(&terminal, control(0.0, f64::from(terminal.board().size()))),
            -1.0
        );
        let score =
            crate::targets::normalized_score(territory::areas(terminal.position().stones()));
        assert_eq!(
            u,
            control(1.0, f64::from(terminal.board().size())).score(
                color_sign(terminal.on_move()) * score,
                0.0,
                1.0
            )
        );
        let draw = Game::default().pass().unwrap().pass().unwrap();
        assert_eq!(
            terminal_utility(&draw, control(0.3, f64::from(draw.board().size()))),
            -0.7
        );
    }

    #[test]
    fn known_jigo_stays_a_loss_through_backups_and_mixed_evidence() {
        let mut rng = StdRng::seed_from_u64(41);
        let terminal = Game::default().pass().unwrap().pass().unwrap();
        assert_eq!(black_outcome(&terminal), 0.0); // The recorded result stays a draw.
        for weight in [0.0, 0.5, 1.0] {
            let expected = -(1.0 - weight);
            let value = terminal_search_value(
                &terminal,
                control(weight, f64::from(terminal.board().size())),
            );
            assert_eq!(value.value, expected);
            assert_eq!(value.flipped().value, expected);
            assert_eq!(value.flipped().flipped(), value);
            let mut parent = Node::new(Game::default().pass().unwrap(), &mut rng);
            parent.update_estimate(Some(value.flipped()));
            let mut root = Node::new(Game::default(), &mut rng);
            root.update_estimate(Some(value.flipped().flipped()));
            assert_eq!(parent.mean(), expected);
            assert_eq!(parent.opponent_mean(), expected);
            assert_eq!(root.mean(), expected);
            assert_eq!(root.opponent_mean(), expected);
            let config = SearchConfig {
                utility: control(weight, 9.0).config,
                ..Default::default()
            };
            parent.expand_pass(&config, &mut rng).unwrap();
            assert_eq!(parent.children[0].child.opponent_mean(), expected);
        }
        let mut node = Node::new(Game::default(), &mut rng);
        node.update_estimate(Some(terminal_search_value(&terminal, control(0.5, 9.0))));
        node.update_estimate(Some(0.75.into())); // Ordinary scalar neural evidence.
        node.update_estimate(None); // Unknown rollouts must not dilute either component.
        assert_eq!(node.mean(), 0.125);
        assert_eq!(node.opponent_mean(), -0.625);
        assert_eq!(node.value_visits, 2);
        assert_eq!(SearchValue::from(0.75).flipped().value, -0.75);
    }

    #[test]
    fn both_searches_prefer_unknown_continuation_to_an_immediate_jigo() {
        let config = SearchConfig {
            cpuct: 0.001,
            widening: 0.01,
            ..Default::default()
        };
        for neural in [false, true] {
            let mut rng = StdRng::seed_from_u64(11);
            let game = Game::default().pass().unwrap();
            let mut root = Node::new(game.clone(), &mut rng);
            root.expand_pass(&config, &mut rng).unwrap();
            let action = Action::from_index(700_700).unwrap();
            let mut child = Node::new(action.apply(&game).unwrap(), &mut rng);
            child.importance = 1.0;
            root.children.push(Edge { action, child });
            root.update_estimate(Some(0.0.into()));
            root.neural = Some(SampledPolicy {
                pass: 0.5,
                placement: 0.5,
                candidates: vec![],
            });
            if neural {
                root.simulate_neural(
                    &mut FixedEvaluator { calls: 0 },
                    &config,
                    &mut rng,
                    &mut RolloutStats::default(),
                    None,
                )
                .unwrap();
            } else {
                root.simulate(&config, &mut rng, &mut RolloutStats::default());
            }
            assert_eq!(
                root.children[0].child.visits, 0,
                "jigo must not become a win"
            );
            assert_eq!(root.children[1].child.visits, 1);
        }
    }

    #[test]
    fn invalid_search_settings_are_rejected() {
        for config in [
            SearchConfig {
                simulations: 0,
                ..SearchConfig::default()
            },
            SearchConfig {
                cpuct: f64::NAN,
                ..SearchConfig::default()
            },
            SearchConfig {
                widening_exponent: 1.0,
                ..SearchConfig::default()
            },
            SearchConfig {
                proposal_attempts: 0,
                ..SearchConfig::default()
            },
        ] {
            assert!(config.validate().is_err());
        }
    }
}
