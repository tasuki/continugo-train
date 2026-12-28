//! Native CPU/CUDA ONNX inference. The same graphs and rules serve both devices.
//! CUDA registration is mandatory when requested; no silent CPU fallback.
//! Coarse cell proposals bound exact work; value-only leaves never score moves.

mod batch;
pub mod batching;
mod cache;
mod normalization;
mod proposals;
pub(crate) mod root_noise;
pub(crate) mod root_temperature;
pub use batch::InferenceOutput;
use cache::ContextCache;

use crate::features::{coarse_planes, move_features};
use continugo_rules::Game;
use ort::{
    execution_providers::{
        CUDAExecutionProvider, ExecutionProvider, cuda::CUDAExecutionProviderCuDNNConvAlgoSearch,
    },
    session::Session,
};
use serde::Deserialize;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum InferenceDevice {
    Cpu,
    Cuda,
}
impl InferenceDevice {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Debug)]
pub struct Evaluation {
    pub value: f64,
    pub score: f64,
    pub score_stdev: f64,
    /// Row-major, square, side-to-move-relative ownership (new exports only).
    pub ownership: Option<Arc<Vec<f32>>>,
    pub feature_schema: u32,
    /// Inference log probabilities in action-ID order, pass at 1,000,000.
    /// Unselected/illegal coordinates are -inf. Selected nonempty cells share
    /// the full placement mass, preserving the global coarse P(pass).
    /// With no selected legal placement, pass has probability one.
    pub logits: Vec<f32>,
    /// Exact legality at analyzed coordinates; zero also means unselected or
    /// unchecked (including pruned coordinates inside geometry-mode cells).
    pub legal: Vec<u8>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct LeafEstimate {
    pub value: f64,
    pub score: f64,
    pub score_stdev: f64,
}

impl LeafEstimate {
    pub fn validate(self, board_size: f64) -> Result<(), String> {
        if !board_size.is_finite() || board_size <= 0.0 {
            return Err("board size must be finite and positive".into());
        }
        if !self.score_stdev.is_finite() || self.score_stdev < 0.0 {
            return Err("score standard deviation must be finite and nonnegative".into());
        }
        if !self.value.is_finite() || !(-1.0..=1.0).contains(&self.value) || !self.score.is_finite()
        {
            return Err(format!(
                "invalid neural outcome/score estimate: value={}, score={}",
                self.value, self.score
            ));
        }
        let area = board_size.powi(2);
        if !(self.score * area).is_finite() || !(self.score_stdev * area * 5.0).is_finite() {
            return Err("score point conversion overflow".into());
        }
        Ok(())
    }

    pub fn utility(
        self,
        context: crate::score_utility::UtilityContext,
        perspective: f64,
    ) -> Result<f64, String> {
        self.validate(context.board_size)?;
        context.config.validate()?;
        if !context.center_black.is_finite() || !matches!(perspective, -1.0 | 1.0) {
            return Err("invalid utility center or perspective".into());
        }
        Ok(context.config.win_loss_utility_factor * self.value
            + context.score(self.score, self.score_stdev, perspective))
    }
}

#[cfg(test)]
mod utility_tests {
    use super::*;

    #[test]
    fn blends_bounded_components_and_validates_uncertainty() {
        let estimate = LeafEstimate {
            value: 0.8,
            score: -0.2,
            score_stdev: 0.3,
        };
        use crate::score_utility::{UtilityConfig, UtilityContext};
        let context = UtilityContext::new(UtilityConfig::default(), 9.0, 10.0);
        let score = context.score(-0.2, 0.3, 1.0);
        assert!((estimate.utility(context, 1.0).unwrap() - (0.8 + score)).abs() < 1e-12);
        let outcome = UtilityContext::new(UtilityConfig::outcome_only(), 9.0, 0.0);
        assert_eq!(estimate.utility(outcome, 1.0).unwrap(), estimate.value);
        for invalid in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(
                LeafEstimate {
                    score_stdev: invalid,
                    ..estimate
                }
                .utility(context, 1.0)
                .is_err()
            );
        }
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                estimate
                    .utility(
                        UtilityContext {
                            board_size: invalid,
                            ..context
                        },
                        1.0
                    )
                    .is_err()
            );
        }
        let unbounded = LeafEstimate {
            score: 3.0,
            score_stdev: 2.0,
            ..estimate
        };
        assert!(unbounded.utility(context, 1.0).unwrap().is_finite());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                LeafEstimate {
                    score: invalid,
                    ..estimate
                }
                .utility(context, 1.0)
                .is_err()
            );
        }
    }
}

pub trait Evaluator {
    fn evaluate(&mut self, game: &Game) -> Result<Evaluation, String>;
    /// Search supplies a per-node RNG seed so exploration varies across games
    /// without depending on inference queue order. Test evaluators may ignore it.
    fn evaluate_seeded(&mut self, game: &Game, _seed: u64) -> Result<Evaluation, String> {
        self.evaluate(game)
    }
    /// Expensive self-play roots temper the hierarchical policy, then perturb
    /// coarse cells with noise before selection.
    /// Non-coarse test evaluators retain their ordinary seeded behavior.
    fn evaluate_noisy_root(&mut self, game: &Game, seed: u64) -> Result<Evaluation, String> {
        self.evaluate_seeded(game, seed)
    }
    /// Cell budgets belong to each query, never to the cached encoder context.
    fn evaluate_search(
        &mut self,
        game: &Game,
        seed: u64,
        root_noise: bool,
        _top_cells: Option<usize>,
        _exploration_cells: Option<usize>,
    ) -> Result<Evaluation, String> {
        if root_noise {
            self.evaluate_noisy_root(game, seed)
        } else {
            self.evaluate_seeded(game, seed)
        }
    }
    fn model_id(&self) -> &str;
    fn network_name(&self) -> &str {
        self.model_id()
    }
    fn estimate(&mut self, game: &Game) -> Result<LeafEstimate, String> {
        let evaluation = self.evaluate(game)?;
        Ok(LeafEstimate {
            value: evaluation.value,
            score: evaluation.score,
            score_stdev: evaluation.score_stdev,
        })
    }
    fn value(&mut self, game: &Game) -> Result<f64, String> {
        Ok(self.estimate(game)?.value)
    }
}

#[derive(Deserialize)]
struct FeatureSpec {
    schema: u32,
    policy: String,
    #[serde(default)]
    value: String,
    #[serde(default)]
    trunk: String,
    targets: String,
    coarse: Vec<String>,
    moves: Vec<String>,
    #[serde(default)]
    globals: Vec<String>,
    samples_per_diameter: usize,
}
// Runtime policy budgets, not network architecture or bundle metadata.
pub const DEFAULT_TOP_CELLS: usize = 32;
pub const DEFAULT_EXPLORATION_CELLS: usize = 0;

#[derive(Deserialize)]
struct Config {
    #[serde(default)]
    global_inputs: usize,
    #[serde(default)]
    score_distribution: Option<String>,
    chunk_size: usize,
    policy_hidden: usize,
}
#[derive(Deserialize)]
struct Metadata {
    checkpoint_sha256: String,
    network_name: Option<String>,
    config: Config,
    feature_spec: FeatureSpec,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct InferenceStats {
    pub calls: u64,
    pub value_calls: u64,
    pub feature_seconds: f64,
    pub coarse_seconds: f64,
    pub coarse_stages: crate::features::CoarseProfile,
    pub move_seconds: f64,
    pub encoder_seconds: f64,
    pub scorer_seconds: f64,
    pub encoder_positions: u64,
    pub encoder_batches: u64,
    pub encoder_max_batch: usize,
    pub scorer_batches: u64,
    pub scorer_positions: u64,
    pub scorer_max_batch: usize,
    /// Actual exact rows, excluding padding; no million-coordinate scan.
    pub exact_coordinates: u64,
    pub selected_cells: u64,
    pub proposal_seconds: f64,
    pub proposal_preliminary: u64,
    pub proposal_overflow: u64,
    /// Disjoint proposal-source/shared stages; populated only with profile_coarse.
    pub proposal_stages: crate::geometry_proposals::ProposalProfile,
    /// Worker queue/collection delay and end-to-end request latency, summed.
    pub queue_seconds: f64,
    pub request_seconds: f64,
    pub requests: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_evictions: u64,
    pub cache_entries: usize,
    /// Encoded context + optional proposal geometry; excludes Game keys/allocator overhead.
    pub cache_bytes: usize,
}

pub struct OnnxEvaluator {
    encoder: Session,
    encoder_has_ownership: bool,
    scorer: Session,
    metadata: Metadata,
    feature_pool: Option<Arc<rayon::ThreadPool>>,
    cache: Arc<Mutex<ContextCache>>,
    pub device: InferenceDevice,
    pub stats: InferenceStats,
    /// Opt-in coarse-group and geometry-proposal stage clocks, independent of cache.
    pub profile_coarse: bool,
    geometry_budget: Option<usize>,
}

impl OnnxEvaluator {
    pub fn feature_schema(&self) -> u32 {
        self.metadata.feature_spec.schema
    }

    pub fn samples_per_diameter(&self) -> usize {
        self.metadata.feature_spec.samples_per_diameter
    }

    pub fn geometry_budget(&self) -> Option<usize> {
        self.geometry_budget
    }

    pub fn proposal_policy(&self) -> &'static str {
        if self.geometry_budget.is_some() {
            crate::geometry_proposals::VERSION
        } else {
            "complete-cells-v1"
        }
    }

    pub fn load(
        directory: &Path,
        library: Option<&Path>,
        threads: usize,
        device: InferenceDevice,
    ) -> Result<Self, String> {
        Self::load_inner(directory, library, threads, device)
            .map_err(|error| format!("ONNX {} load: {error}", device.name()))
    }

    /// A single bounded CPU pool, reused for every position. Reconfiguration
    /// clears the per-model context cache, never mutating the model or rules.
    pub fn configure_features(&mut self, threads: usize, cache_bytes: usize) -> Result<(), String> {
        if threads == 0 {
            return Err("feature thread count must be positive".into());
        }
        let pool = if threads == 1 {
            None
        } else {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("features-{i}"))
                    .build()
                    .map_err(|error| format!("feature pool: {error}"))?,
            )
        };
        self.feature_pool = pool.map(Arc::new);
        self.cache = Arc::new(Mutex::new(ContextCache::new(
            cache_bytes.min(crate::retained_memory::limit()),
        )));
        self.stats.cache_entries = 0;
        self.stats.cache_bytes = 0;
        Ok(())
    }

    /// Select geometry proposals with a budget, or complete cells with None.
    /// Changing modes clears contexts so geometry is never missing on a cache hit.
    pub fn configure_geometry(&mut self, budget: Option<usize>) -> Result<(), String> {
        if budget.is_some_and(|b| b == 0 || b > 128) {
            return Err("geometry budget must be in 1..=128".into());
        }
        if budget.is_some() && !matches!(self.feature_schema(), 5..=8) {
            return Err("geometry proposals require feature schema 5 through 8".into());
        }
        if self.geometry_budget != budget {
            self.cache.lock().unwrap().clear();
            self.stats.cache_entries = 0;
            self.stats.cache_bytes = 0;
        }
        self.geometry_budget = budget;
        Ok(())
    }

    /// The same candidate generator/cell selection as policy inference, for dots
    /// and coverage diagnostics. No fine features or search are run here.
    pub fn geometry_shortlist(
        &mut self,
        game: &Game,
        seed: u64,
    ) -> Result<crate::geometry_proposals::Shortlist, String> {
        let budget = self
            .geometry_budget
            .ok_or("enable geometry proposals first")?;
        let context = self
            .contexts(&[game])
            .map_err(|e| e.to_string())?
            .pop()
            .unwrap();
        let selected = proposals::select(
            game,
            &context.cells,
            DEFAULT_TOP_CELLS,
            DEFAULT_EXPLORATION_CELLS,
            seed,
        );
        let started = std::time::Instant::now();
        let shortlist = crate::geometry_proposals::generate_with_schema(
            game,
            context.geometry.as_ref().ok_or("missing geometry")?,
            context.resolution,
            &selected,
            budget,
            seed,
            self.feature_schema(),
            self.profile_coarse,
        )?;
        self.stats.proposal_seconds += started.elapsed().as_secs_f64();
        if let Some(profile) = &shortlist.profile {
            self.stats.proposal_stages.merge(profile);
        }
        self.stats.proposal_preliminary += shortlist.preliminary_candidates as u64;
        self.stats.proposal_overflow += shortlist.protected_overflow as u64;
        self.stats.selected_cells += selected.len() as u64;
        Ok(shortlist)
    }

    fn load_inner(
        directory: &Path,
        library: Option<&Path>,
        threads: usize,
        device: InferenceDevice,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if threads == 0 {
            return Err("ONNX thread count must be positive".into());
        }
        let library = library.map(Path::to_path_buf)
            .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(Into::into))
            .ok_or("set ORT_DYLIB_PATH or --ort-library to an ONNX Runtime >=1.20 shared library (see docs/current/inference.md)")?;
        if !library.is_file() {
            return Err(format!("runtime library does not exist: {}", library.display()).into());
        }
        ort::init_from(library.to_string_lossy())
            .with_telemetry(false)
            .commit()?;
        if device == InferenceDevice::Cuda && !CUDAExecutionProvider::default().is_available()? {
            return Err("CUDA requested but this ONNX Runtime has no CUDA execution provider; use setup-gpu or explicitly select cpu".into());
        }
        let load = |name: &str| -> ort::Result<Session> {
            let mut builder = Session::builder()?
                .with_intra_threads(threads)?
                .with_inter_threads(1)?
                .with_config_entry("session.intra_op.allow_spinning", "0")?
                .with_config_entry("session.inter_op.allow_spinning", "0")?;
            if device == InferenceDevice::Cuda {
                builder = builder.with_execution_providers([CUDAExecutionProvider::default()
                    .with_device_id(0)
                    .with_tf32(false)
                    .with_conv_algorithm_search(CUDAExecutionProviderCuDNNConvAlgoSearch::Heuristic)
                    .with_conv_max_workspace(false)
                    .with_memory_limit(2 * 1024 * 1024 * 1024)
                    .build()
                    .error_on_failure()])?;
            }
            if let Some(path) = std::env::var_os("CONTINUGO_ORT_PROFILE") {
                builder = builder.with_profiling(PathBuf::from(path).join(name))?;
            }
            builder.commit_from_file(directory.join(name))
        };
        let encoder = load("encoder.onnx")?;
        let scorer = load("policy.onnx")?;
        let encoder_metadata = encoder
            .metadata()?
            .custom("continugo")?
            .ok_or("missing encoder feature metadata")?;
        let scorer_metadata = scorer
            .metadata()?
            .custom("continugo")?
            .ok_or("missing scorer feature metadata")?;
        if encoder_metadata != scorer_metadata {
            return Err("encoder/scorer metadata do not match (mixed model files)".into());
        }
        let metadata: Metadata = serde_json::from_str(&encoder_metadata).map_err(|e| {
            format!("incompatible selective-policy metadata; retrain/re-export: {e}")
        })?;
        let spec = &metadata.feature_spec;
        let planes = coarse_planes(spec.schema)?;
        let (trunk, globals): (&str, &[&str]) = if spec.schema >= 7 {
            (
                "global-pooling-scalars-v1",
                &["coarse_width_div100", "komi_self_div_board_area"],
            )
        } else {
            ("global-pooling-v1", &[])
        };
        let legacy = spec.schema < 7 && spec.trunk.is_empty() && spec.value.is_empty();
        if (!legacy && spec.trunk != trunk)
            || spec.globals != globals
            || metadata.config.global_inputs != globals.len()
            || (!legacy
                && spec.value
                    != if spec.schema >= 7 {
                        "shared-gaussian-linear-v2"
                    } else {
                        "shared-gaussian-v1"
                    })
            || metadata
                .config
                .score_distribution
                .as_deref()
                .unwrap_or("tanh-sigmoid")
                != if spec.schema >= 7 {
                    "linear-softplus"
                } else {
                    "tanh-sigmoid"
                }
            || spec.policy
                != if spec.schema == 8 {
                    "centered-cells-v1"
                } else {
                    "cells-v1"
                }
            || spec.coarse != planes
            || spec.moves != move_features(spec.schema)?
            || spec.samples_per_diameter == 0
            || spec.targets
                != if spec.schema >= 7 {
                    crate::targets::TARGET_VERSION
                } else {
                    crate::targets::LEGACY_TARGET_VERSION
                }
            || metadata.config.chunk_size == 0
            || metadata.config.policy_hidden == 0
            || metadata.checkpoint_sha256.len() != 64
            || !metadata
                .checkpoint_sha256
                .bytes()
                .all(|c| c.is_ascii_hexdigit())
        {
            return Err("incompatible feature/architecture metadata".into());
        }
        // Schema 4 uses complete cells; schemas 5–8 use geometry proposals.
        let geometry_budget =
            matches!(spec.schema, 5..=8).then_some(crate::geometry_proposals::DEFAULT_BUDGET);
        let encoder_has_ownership = encoder.outputs.iter().any(|o| o.name == "ownership");
        Ok(Self {
            encoder,
            encoder_has_ownership,
            scorer,
            metadata,
            device,
            feature_pool: None,
            cache: Arc::new(Mutex::new(ContextCache::new(0))),
            stats: InferenceStats::default(),
            profile_coarse: false,
            geometry_budget,
        })
    }
}

impl Evaluator for OnnxEvaluator {
    fn evaluate(&mut self, game: &Game) -> Result<Evaluation, String> {
        match self.evaluate_batch(&[(game, true)])?.pop().unwrap() {
            InferenceOutput::Policy(evaluation) => Ok(evaluation),
            InferenceOutput::Value(_) => unreachable!(),
        }
    }
    fn evaluate_seeded(&mut self, game: &Game, seed: u64) -> Result<Evaluation, String> {
        self.evaluate_policy(game, seed, false, None, None)
    }
    fn evaluate_noisy_root(&mut self, game: &Game, seed: u64) -> Result<Evaluation, String> {
        self.evaluate_policy(game, seed, true, None, None)
    }
    fn evaluate_search(
        &mut self,
        game: &Game,
        seed: u64,
        root_noise: bool,
        top_cells: Option<usize>,
        exploration_cells: Option<usize>,
    ) -> Result<Evaluation, String> {
        self.evaluate_policy(game, seed, root_noise, top_cells, exploration_cells)
    }
    fn model_id(&self) -> &str {
        &self.metadata.checkpoint_sha256
    }
    fn network_name(&self) -> &str {
        self.metadata
            .network_name
            .as_deref()
            .unwrap_or(self.model_id())
    }
    fn estimate(&mut self, game: &Game) -> Result<LeafEstimate, String> {
        match self.evaluate_batch(&[(game, false)])?.pop().unwrap() {
            InferenceOutput::Value(value) => Ok(value),
            InferenceOutput::Policy(_) => unreachable!(),
        }
    }
}

impl OnnxEvaluator {
    fn evaluate_policy(
        &mut self,
        game: &Game,
        seed: u64,
        root_noise: bool,
        top_cells: Option<usize>,
        exploration_cells: Option<usize>,
    ) -> Result<Evaluation, String> {
        let context = self
            .contexts(&[game])
            .map_err(|e| format!("ONNX contexts: {e}"))?
            .pop()
            .unwrap();
        self.policies(&[(
            game,
            context,
            seed,
            root_noise,
            top_cells,
            exploration_cells,
        )])
        .map_err(|e| format!("ONNX policies: {e}"))?
        .pop()
        .ok_or_else(|| "missing policy".into())
    }
}
