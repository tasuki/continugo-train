//! Resolution-bucketed encoding and selective exact scoring. Schema 5 defaults
//! to direct geometric proposals; complete cells remain a reference/legacy mode.
use super::{Evaluation, LeafEstimate, OnnxEvaluator, cache::Context};
use crate::{
    buffer_pool::Buffer,
    features::{FeatureExtractor, resolution_for_board},
};
use continugo_rules::{Action, COORDINATE_ACTIONS, Game};
use ort::value::Tensor;
use rayon::prelude::*;
use std::{borrow::Cow, collections::BTreeMap, sync::Arc, time::Instant};

const SCORER_ROW_BUDGET: usize = 262_144;
const GEOMETRY_CELL_LIMIT: usize = 3;

/// Drop lower-scoring coordinates before the within-cell softmax. Illegal
/// coordinates already have a nonfinite score and cannot take up a slot.
fn cap_geometry_cells(actions: &[Action], scores: &mut [f32], grid: crate::cells::Partition) {
    let mut best = BTreeMap::new();
    let missing = usize::MAX;
    for (i, action) in actions.iter().enumerate() {
        let score = scores[i];
        if !score.is_finite() {
            continue;
        }
        let top = best
            .entry(grid.cell(action.index()))
            .or_insert([missing; GEOMETRY_CELL_LIMIT]);
        if let Some(slot) = top.iter().position(|&other| {
            other == missing
                || score > scores[other]
                || (score == scores[other] && action.index() < actions[other].index())
        }) {
            let evicted = top[GEOMETRY_CELL_LIMIT - 1];
            top[slot..].rotate_right(1);
            top[slot] = i;
            if evicted != missing {
                scores[evicted] = f32::NEG_INFINITY;
            }
        } else {
            scores[i] = f32::NEG_INFINITY;
        }
    }
}

#[derive(Debug)]
pub enum InferenceOutput {
    Value(LeafEstimate),
    Policy(Evaluation),
}

type Error = Box<dyn std::error::Error>;

// Game, shared encoder context, seed, root noise, and per-query cell overrides.
type PolicyQuery<'a> = (
    &'a Game,
    Arc<Context>,
    u64,
    bool,
    Option<usize>,
    Option<usize>,
);

pub(super) type CoarseRaster = (
    Buffer<f32>,
    crate::features::CoarseProfile,
    Option<Arc<crate::geometry_proposals::Geometry>>,
);

/// Immutable extraction recipe sharing the execution worker's bounded CPU pool
/// and cache, but not its ONNX sessions or mutable inference counters.
pub(super) struct CoarsePreparer {
    pub cache: Arc<std::sync::Mutex<super::cache::ContextCache>>,
    pool: Option<Arc<rayon::ThreadPool>>,
    density: usize,
    schema: u32,
    profile: bool,
    geometry: bool,
}

impl CoarsePreparer {
    /// Hints retain request order; duplicates and currently cached games need no
    /// extraction. Execution rechecks the cache and handles intervening eviction.
    pub fn prepare(&self, games: &[&Game]) -> Result<Vec<Option<CoarseRaster>>, String> {
        let extract = |i: usize| {
            if games[..i].iter().any(|g| *g == games[i])
                || self.cache.lock().unwrap().contains(games[i])
            {
                return Ok(None);
            }
            let raster = if self.geometry {
                FeatureExtractor::with_geometry(games[i], self.density, self.schema, self.profile)
                    .map(|(e, p)| (e.coarse, p, e.geometry))
            } else if self.profile {
                FeatureExtractor::profiled_with_schema(games[i], self.density, self.schema)
                    .map(|(e, p)| (e.coarse, p, None))
            } else {
                FeatureExtractor::with_schema(games[i], self.density, self.schema)
                    .map(|e| (e.coarse, Default::default(), None))
            }?;
            Ok(Some(raster))
        };
        match &self.pool {
            Some(pool) => pool.install(|| (0..games.len()).into_par_iter().map(extract).collect()),
            None => (0..games.len()).map(extract).collect(),
        }
    }
}

impl OnnxEvaluator {
    /// Each tuple requests either a selective cell policy (true) or only a value.
    /// Mixed resolutions are bucketed, not padded. Outputs retain request order.
    pub fn evaluate_batch(
        &mut self,
        queries: &[(&Game, bool)],
    ) -> Result<Vec<InferenceOutput>, String> {
        let games: Vec<_> = queries.iter().map(|q| q.0).collect();
        let contexts = self
            .contexts(&games)
            .map_err(|e| format!("ONNX contexts: {e}"))?;
        let policies: Vec<_> = queries
            .iter()
            .zip(&contexts)
            .filter(|(q, _)| q.1)
            .map(|(q, c)| (q.0, Arc::clone(c), 0, false, None, None))
            .collect();
        let mut evaluations = self
            .policies(&policies)
            .map_err(|e| format!("ONNX policies: {e}"))?
            .into_iter();
        Ok(queries
            .iter()
            .zip(contexts)
            .map(|(q, c)| {
                if q.1 {
                    InferenceOutput::Policy(evaluations.next().unwrap())
                } else {
                    self.stats.value_calls += 1;
                    InferenceOutput::Value(LeafEstimate {
                        value: c.value,
                        score: c.score,
                        score_stdev: c.score_stdev,
                    })
                }
            })
            .collect())
    }

    pub(super) fn cached_context(&mut self, game: &Game) -> Option<Arc<Context>> {
        let context = self.cache.lock().unwrap().get(game)?;
        self.stats.cache_hits += 1;
        self.cache_stats();
        Some(context)
    }

    fn cache_stats(&mut self) {
        let cache = self.cache.lock().unwrap();
        self.stats.cache_entries = cache.len();
        self.stats.cache_bytes = cache.bytes;
    }

    pub(super) fn coarse_preparer(&self) -> CoarsePreparer {
        CoarsePreparer {
            cache: Arc::clone(&self.cache),
            pool: self.feature_pool.clone(),
            density: self.metadata.feature_spec.samples_per_diameter,
            schema: self.metadata.feature_spec.schema,
            profile: self.profile_coarse,
            geometry: self.geometry_budget.is_some(),
        }
    }

    pub(super) fn contexts(&mut self, games: &[&Game]) -> Result<Vec<Arc<Context>>, Error> {
        self.contexts_prepared(games, None)
    }

    pub(super) fn contexts_prepared(
        &mut self,
        games: &[&Game],
        mut prepared: Option<&mut [Option<CoarseRaster>]>,
    ) -> Result<Vec<Arc<Context>>, Error> {
        if games.iter().any(|g| g.is_finished()) {
            return Err("cannot evaluate a finished game".into());
        }
        let mut result = vec![None; games.len()];
        let mut pending: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut duplicates = Vec::new();
        for (i, game) in games.iter().enumerate() {
            if let Some(context) = self.cached_context(game) {
                result[i] = Some(context);
                continue;
            }
            self.stats.cache_misses += 1;
            // Identical openings in independent games need only one execution,
            // even when caching is disabled or the payload exceeds its budget.
            if let Some(j) = games[..i].iter().position(|other| *other == *game) {
                duplicates.push((i, j));
            } else {
                let size = resolution_for_board(
                    game.board(),
                    self.metadata.feature_spec.samples_per_diameter,
                    self.feature_schema(),
                )?;
                pending.entry(size).or_default().push(i);
            }
        }
        for (size, indices) in pending {
            let tick = Instant::now();
            let density = self.metadata.feature_spec.samples_per_diameter;
            let schema = self.metadata.feature_spec.schema;
            let profile = self.profile_coarse;
            let geometry = self.geometry_budget.is_some();
            let extract = |&i: &usize| {
                if geometry {
                    FeatureExtractor::with_geometry(games[i], density, schema, profile)
                        .map(|(e, stages)| (e.coarse, stages, e.geometry))
                } else if profile {
                    FeatureExtractor::profiled_with_schema(games[i], density, schema)
                        .map(|(e, stages)| (e.coarse, stages, None))
                } else {
                    FeatureExtractor::with_schema(games[i], density, schema)
                        .map(|e| (e.coarse, Default::default(), None))
                }
            };
            let hints: Vec<_> = indices
                .iter()
                .map(|&i| (i, prepared.as_deref_mut().and_then(|p| p[i].take())))
                .collect();
            let all_ready = hints.iter().all(|(_, hint)| hint.is_some());
            let extract_hint = |(i, hint): (usize, Option<CoarseRaster>)| {
                hint.map(Ok).unwrap_or_else(|| extract(&i))
            };
            let rasters: Result<Vec<_>, _> = if all_ready {
                // Only move already-prepared buffers. Submitting this to the
                // shared pool would make execution wait for next-batch work.
                hints.into_iter().map(extract_hint).collect()
            } else {
                match &self.feature_pool {
                    Some(pool) => {
                        pool.install(|| hints.into_par_iter().map(extract_hint).collect())
                    }
                    None => hints.into_iter().map(extract_hint).collect(),
                }
            };
            let planes = self.metadata.feature_spec.coarse.len();
            let mut coarse = Buffer::filled(indices.len() * planes * size * size, 0.0);
            let mut offset = 0;
            let mut geometries = Vec::with_capacity(indices.len());
            for (raster, stages, geometry) in rasters? {
                coarse[offset..offset + raster.len()].copy_from_slice(&raster);
                offset += raster.len();
                self.stats.coarse_stages.merge(&stages);
                geometries.push(geometry);
            }
            let seconds = tick.elapsed().as_secs_f64();
            self.stats.coarse_seconds += seconds;
            self.stats.feature_seconds += seconds;
            let tick = Instant::now();
            let batch = indices.len();
            let inputs: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> = vec![(
                "coarse".into(),
                coarse.tensor([batch, planes, size, size])?.into(),
            )];
            let encoded = if schema >= 7 {
                let komi: Vec<f32> = indices
                    .iter()
                    .map(|&i| {
                        let game = games[i];
                        (-crate::search::color_sign(game.on_move()) * game.komi()
                            / f64::from(game.board().size()).powi(2)) as f32
                    })
                    .collect();
                let mut inputs = inputs;
                inputs.push(("komi".into(), Tensor::from_array(([batch], komi))?.into()));
                self.encoder.run(inputs)?
            } else {
                self.encoder.run(inputs)?
            };
            let (shape, spatial) = encoded["spatial"].try_extract_raw_tensor::<f32>()?;
            let (_, pass) = encoded["pass_logit"].try_extract_raw_tensor::<f32>()?;
            let (value_shape, value) = encoded["value"].try_extract_raw_tensor::<f32>()?;
            let (score_shape, score) = encoded["score"].try_extract_raw_tensor::<f32>()?;
            // Original separate-head checkpoints predict a point score, not a
            // distribution. Zero deviation recovers deterministic score utility;
            // never invent a learned uncertainty or migrate their weights.
            let legacy = self.metadata.feature_spec.value.is_empty();
            let point_stdev = vec![0.0; batch];
            let (stdev_shape, stdev): (&[i64], &[f32]) = if legacy {
                (&[batch as i64], &point_stdev)
            } else {
                let (shape, values) = encoded["score_stdev"].try_extract_raw_tensor::<f32>()?;
                (shape, values)
            };
            let (cell_shape, cells) = encoded["cells"].try_extract_raw_tensor::<f32>()?;
            let ownership = if self.encoder_has_ownership {
                let (shape, values) = encoded["ownership"].try_extract_raw_tensor::<f32>()?;
                if shape != [batch as i64, size as i64, size as i64]
                    || values
                        .iter()
                        .any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v))
                {
                    return Err("invalid encoder ownership".into());
                }
                Some(values)
            } else {
                None
            };
            let stride = self.metadata.config.policy_hidden * size * size;
            if shape
                != [
                    batch as i64,
                    self.metadata.config.policy_hidden as i64,
                    size as i64,
                    size as i64,
                ]
                || cell_shape != [batch as i64, (size * size) as i64]
                || cells.iter().any(|v| !v.is_finite())
                || pass.len() != batch
                || value_shape != [batch as i64]
                || score_shape != [batch as i64]
                || value.len() != batch
                || score.len() != batch
                || stdev_shape != [batch as i64]
                || stdev.len() != batch
                || stdev
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.0 || (!legacy && *v == 0.0))
                || spatial.iter().chain(pass).any(|v| !v.is_finite())
                || value
                    .iter()
                    .any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v))
                || score.iter().any(|v| !v.is_finite())
            {
                return Err("invalid encoder outputs".into());
            }
            for (row, i) in indices.into_iter().enumerate() {
                // Legacy score heads predict raw territory, not net compensation.
                let k = if schema >= 7 {
                    0.0
                } else {
                    games[i].komi() / f64::from(games[i].board().size()).powi(2)
                };
                let context = Arc::new(Context {
                    resolution: size,
                    ownership: ownership
                        .map(|v| Arc::new(v[row * size * size..(row + 1) * size * size].to_vec())),
                    spatial: spatial[row * stride..(row + 1) * stride].to_vec(),
                    cells: cells[row * size * size..(row + 1) * size * size].to_vec(),
                    pass: pass[row],
                    value: f64::from(value[row]),
                    score: f64::from(score[row])
                        - crate::search::color_sign(games[i].on_move()) * k,
                    score_stdev: f64::from(stdev[row]),
                    geometry: geometries[row].take(),
                });
                self.stats.cache_evictions +=
                    self.cache
                        .lock()
                        .unwrap()
                        .insert(games[i], Arc::clone(&context)) as u64;
                result[i] = Some(context);
            }
            self.stats.encoder_seconds += tick.elapsed().as_secs_f64();
            self.stats.encoder_positions += batch as u64;
            self.stats.encoder_batches += 1;
            self.stats.encoder_max_batch = self.stats.encoder_max_batch.max(batch);
        }
        for (i, j) in duplicates {
            result[i] = result[j].clone();
        }
        self.cache_stats();
        Ok(result.into_iter().map(Option::unwrap).collect())
    }

    pub(super) fn policies(
        &mut self,
        queries: &[PolicyQuery<'_>],
    ) -> Result<Vec<Evaluation>, Error> {
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut result: Vec<Option<Evaluation>> = (0..queries.len()).map(|_| None).collect();
        for (i, (_, context, _, _, _, _)) in queries.iter().enumerate() {
            groups.entry(context.resolution).or_default().push(i);
        }
        // Each position needs room for at least one candidate row per scorer
        // call. Split oversized groups on the position axis before chunking
        // candidates, without limiting the input batch or repeating encoding.
        let groups = groups.iter().flat_map(|(&size, indices)| {
            indices
                .chunks(SCORER_ROW_BUDGET)
                .map(move |chunk| (size, chunk))
        });
        for (size, indices) in groups {
            let grid = crate::cells::Partition::new(size, self.feature_schema());
            let batch = indices.len();
            let tick = Instant::now();
            let extractors: Vec<_> = indices
                .iter()
                .map(|&i| {
                    FeatureExtractor::for_moves_with_density(
                        queries[i].0,
                        self.feature_schema(),
                        self.samples_per_diameter(),
                    )
                })
                .collect::<Result<_, _>>()?;
            let seconds = tick.elapsed().as_secs_f64();
            self.stats.feature_seconds += seconds;
            self.stats.move_seconds += seconds;
            let stride = self.metadata.config.policy_hidden * size * size;
            let mut spatial = Buffer::filled(batch * stride, 0.0);
            for (row, &i) in indices.iter().enumerate() {
                spatial[row * stride..(row + 1) * stride].copy_from_slice(&queries[i].1.spatial);
            }
            // Root temperature and noise are per request, never cached. The
            // existing expensive-root flag gates both; all other queries use T=1.
            let temperatures: Vec<_> = indices
                .iter()
                .map(|&i| {
                    if queries[i].3 {
                        super::root_temperature::schedule(
                            queries[i].0.record().len(),
                            queries[i].0.board().size(),
                        )
                    } else {
                        1.0
                    }
                })
                .collect();
            let coarse: Vec<Cow<'_, [f32]>> = indices
                .iter()
                .enumerate()
                .map(|(row, &i)| {
                    if temperatures[row] == 1.0 {
                        Cow::Borrowed(queries[i].1.cells.as_slice())
                    } else {
                        Cow::Owned(
                            queries[i]
                                .1
                                .cells
                                .iter()
                                .map(|&x| super::root_temperature::logit(x, temperatures[row]))
                                .collect(),
                        )
                    }
                })
                .collect();
            let cell_weights: Vec<Cow<'_, [f32]>> = indices
                .iter()
                .enumerate()
                .map(|(row, &i)| {
                    if queries[i].3 {
                        Cow::Owned(super::root_noise::cell_weights(&coarse[row], queries[i].2))
                    } else {
                        Cow::Borrowed(coarse[row].as_ref())
                    }
                })
                .collect();
            let actions: Vec<_> = indices
                .iter()
                .enumerate()
                .map(|(row, &i)| {
                    let selected = super::proposals::select(
                        queries[i].0,
                        &cell_weights[row],
                        queries[i].4.unwrap_or(super::DEFAULT_TOP_CELLS),
                        queries[i].5.unwrap_or(super::DEFAULT_EXPLORATION_CELLS),
                        queries[i].2,
                    );
                    self.stats.selected_cells += selected.len() as u64;
                    if let Some(budget) = self.geometry_budget {
                        let tick = Instant::now();
                        let shortlist = crate::geometry_proposals::generate_with_schema(
                            queries[i].0,
                            queries[i]
                                .1
                                .geometry
                                .as_ref()
                                .ok_or("missing proposal geometry")?,
                            size,
                            &selected,
                            budget,
                            queries[i].2,
                            self.feature_schema(),
                            self.profile_coarse,
                        )?;
                        self.stats.proposal_seconds += tick.elapsed().as_secs_f64();
                        if let Some(profile) = &shortlist.profile {
                            self.stats.proposal_stages.merge(profile);
                        }
                        self.stats.proposal_preliminary += shortlist.preliminary_candidates as u64;
                        self.stats.proposal_overflow += shortlist.protected_overflow as u64;
                        Ok(shortlist.actions())
                    } else {
                        Ok(grid.actions(&selected))
                    }
                })
                .collect::<Result<_, String>>()?;
            let count = actions.iter().map(Vec::len).max().unwrap_or(0);
            let mut raw: Vec<Vec<f32>> = actions
                .iter()
                .map(|a| vec![f32::NEG_INFINITY; a.len()])
                .collect();
            for (&i, actions) in indices.iter().zip(&actions) {
                self.stats.exact_coordinates += actions.len() as u64;
                result[i] = Some(Evaluation {
                    value: queries[i].1.value,
                    score: queries[i].1.score,
                    score_stdev: queries[i].1.score_stdev,
                    ownership: queries[i].1.ownership.clone(),
                    feature_schema: self.feature_schema(),
                    // Dense IDs are only the search interface, not dense rules work.
                    logits: vec![f32::NEG_INFINITY; COORDINATE_ACTIONS as usize + 1],
                    legal: vec![0; COORDINATE_ACTIONS as usize],
                });
            }
            let chunk = self
                .metadata
                .config
                .chunk_size
                .min(65_536)
                .min(SCORER_ROW_BUDGET / batch);
            for start in (0..count).step_by(chunk) {
                let end = (start + chunk).min(count);
                let width = end - start;
                let tick = Instant::now();
                let extract = |row: usize| {
                    let subset =
                        &actions[row][start.min(actions[row].len())..end.min(actions[row].len())];
                    match &self.feature_pool {
                        Some(pool) => extractors[row].moves_parallel(subset, pool),
                        None => extractors[row].moves(subset),
                    }
                };
                let moves: Vec<_> = match &self.feature_pool {
                    Some(pool) => pool.install(|| {
                        (0..batch)
                            .into_par_iter()
                            .map(extract)
                            .collect::<Result<Vec<_>, _>>()
                    }),
                    None => (0..batch).map(extract).collect(),
                }?;
                let fields = self.metadata.feature_spec.moves.len();
                let mut exact = Buffer::filled(batch * width * fields, 0.0);
                let mut ids = Buffer::filled(batch * width, 0i64);
                for (row, moves) in moves.iter().enumerate() {
                    let offset = row * width * fields;
                    exact[offset..offset + moves.exact.len()].copy_from_slice(&moves.exact);
                    for j in 0..moves.legal.len() {
                        ids[row * width + j] = actions[row][start + j].index() as i64;
                    }
                }
                let seconds = tick.elapsed().as_secs_f64();
                self.stats.feature_seconds += seconds;
                self.stats.move_seconds += seconds;
                let tick = Instant::now();
                let inputs: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> = vec![
                    (
                        "spatial".into(),
                        spatial
                            .tensor([batch, self.metadata.config.policy_hidden, size, size])?
                            .into(),
                    ),
                    ("exact".into(), exact.tensor([batch, width, fields])?.into()),
                    ("actions".into(), ids.tensor([batch, width])?.into()),
                ];
                let output = self.scorer.run(inputs)?;
                let (shape, scores) = output["logits"].try_extract_raw_tensor::<f32>()?;
                if shape != [batch as i64, width as i64] || scores.iter().any(|v| !v.is_finite()) {
                    return Err("invalid scorer outputs".into());
                }
                for (row, moves) in moves.iter().enumerate() {
                    for j in 0..moves.legal.len() {
                        if moves.legal[j] != 0 {
                            raw[row][start + j] = super::root_temperature::logit(
                                scores[row * width + j],
                                temperatures[row],
                            );
                        }
                    }
                }
                self.stats.scorer_seconds += tick.elapsed().as_secs_f64();
                self.stats.scorer_batches += 1;
                self.stats.scorer_max_batch = self.stats.scorer_max_batch.max(batch);
            }
            for (row, &i) in indices.iter().enumerate() {
                if self.geometry_budget.is_some() {
                    cap_geometry_cells(&actions[row], &mut raw[row], grid);
                }
                let context = &queries[i].1;
                let mut maxima = Buffer::filled(size * size, f64::NEG_INFINITY);
                for (action, &score) in actions[row].iter().zip(&raw[row]) {
                    let cell = grid.cell(action.index());
                    maxima[cell] = maxima[cell].max(f64::from(score));
                }
                let mut sums = Buffer::filled(size * size, 0.0f64);
                for (action, &score) in actions[row].iter().zip(&raw[row]) {
                    if score.is_finite() {
                        let cell = grid.cell(action.index());
                        sums[cell] += (f64::from(score) - maxima[cell]).exp();
                    }
                }
                let nonempty: Vec<_> = sums.iter().map(|&sum| sum > 0.0).collect();
                let (cell_logp, pass_logp) = if queries[i].3 {
                    super::normalization::cell_log_probs_with_weights(
                        &coarse[row],
                        super::root_temperature::logit(context.pass, temperatures[row]),
                        &nonempty,
                        &cell_weights[row],
                    )
                } else {
                    super::normalization::cell_log_probs(&context.cells, context.pass, &nonempty)
                };
                let evaluation = result[i].as_mut().unwrap();
                for (action, &score) in actions[row].iter().zip(&raw[row]) {
                    if score.is_finite() {
                        let cell = grid.cell(action.index());
                        let local_logp = f64::from(score) - maxima[cell] - sums[cell].ln();
                        let index = action.index() as usize;
                        evaluation.legal[index] = 1;
                        evaluation.logits[index] = (cell_logp[cell] + local_logp) as f32;
                    }
                }
                evaluation.logits[COORDINATE_ACTIONS as usize] = pass_logp as f32;
            }
            self.stats.calls += batch as u64;
            self.stats.scorer_positions += batch as u64;
        }
        Ok(result.into_iter().map(Option::unwrap).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_keeps_best_legal_scores_per_cell_with_stable_ties() {
        let actions =
            [5, 6, 4, 3, 7, 8, 970, 971, 999_002].map(|id| Action::from_index(id).unwrap());
        let absent = f32::NEG_INFINITY;
        let mut scores = [2.0, 0.0, 2.0, 2.0, absent, 3.0, 0.0, absent, absent];
        cap_geometry_cells(&actions, &mut scores, crate::cells::Partition::new(2, 7));
        assert_eq!(
            scores,
            [absent, absent, 2.0, 2.0, absent, 3.0, 0.0, absent, absent]
        );
    }
}
