//! Read-only report for one rerun of neural MCTS on an SGF position.
use clap::Parser;
use continugo_rules::{Action, Color, Play, sgf};
use continugo_train::{
    inference::{Evaluator, InferenceDevice, OnnxEvaluator},
    replay::ReplayGame,
    search::{SearchConfig, trace_neural_search},
    selfplay::PolicySearchConfig,
};
use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    sgf: PathBuf,
    /// Number of plays already made (e.g. ply 40 explains move 41).
    #[arg(long)]
    ply: usize,
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    ort_library: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    device: InferenceDevice,
    /// Full SearchConfig JSON, for SGFs without self-play settings or to override them.
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    simulations: Option<u32>,
    /// Force root noise. Otherwise inferred from self-play metadata (off with --config).
    #[arg(long)]
    root_noise: bool,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long)]
    viewer_bundle: Option<PathBuf>,
    /// A new directory for the portable viewer and its raw trace.
    #[arg(long)]
    output: PathBuf,
}

fn play_action(play: Play) -> u32 {
    match play {
        Play::Pass(_) => Action::PASS.index(),
        Play::Place(stone) => (stone.spot.x + 1000 * stone.spot.y) as u32,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.output.exists() {
        return Err("--output must be a new directory".into());
    }
    let bundle = args.viewer_bundle.unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../continugo/frontend/viewer/dist/continugo-viewer.js")
    });
    let viewer = fs::read(&bundle).map_err(|e| {
        format!(
            "{}: {e}; build the embedded viewer or set --viewer-bundle",
            bundle.display()
        )
    })?;
    let text = fs::read_to_string(&args.sgf)?;
    let record = sgf::decode_record(&text)?;
    let pos = ReplayGame::load(&text)?.position(args.ply)?;
    let comment = |props: &[sgf::Property]| -> Value {
        props
            .iter()
            .find(|(key, _)| key == "C")
            .and_then(|(_, values)| values.first())
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default()
    };
    let metadata = comment(&record.root);
    let move_meta = record
        .move_properties
        .get(args.ply)
        .map(|p| comment(p))
        .unwrap_or_default();
    let mut root_noise = args.root_noise;
    let (mut config, mode): (SearchConfig, _) = if let Some(path) = args.config {
        (serde_json::from_slice(&fs::read(path)?)?, "custom config")
    } else {
        let settings = metadata
            .get("search")
            .ok_or("SGF has no search settings; supply --config")?;
        let cheap = serde_json::from_value(settings.clone())?;
        if let Some(policy) = metadata.get("policy_search") {
            // ReplayGame has already validated the weight. Remove the
            // legacy train_policy fallback when old SGFs are no longer supported.
            let policy_enabled = move_meta
                .get("policy_weight")
                .and_then(Value::as_f64)
                .map(|weight| weight > 0.0)
                .or_else(|| move_meta.get("train_policy").and_then(Value::as_bool));
            match policy_enabled {
                Some(true) => {
                    let policy: PolicySearchConfig = serde_json::from_value(policy.clone())?;
                    root_noise |= metadata.get("root_noise").is_some_and(|v| !v.is_null());
                    let mut config = policy.search_config(&cheap);
                    if metadata.get("reduce_visits").is_some() {
                        let visits = pos
                            .policy
                            .as_ref()
                            .ok_or("missing recorded policy visits")?;
                        config.simulations = u32::try_from(
                            visits
                                .iter()
                                .map(|target| u64::from(target.visits))
                                .sum::<u64>(),
                        )?;
                    }
                    (config, "recorded policy-training settings")
                }
                Some(false) => (cheap, "recorded base self-play settings"),
                None => {
                    return Err("cannot infer the search tier at this ply; supply --config".into());
                }
            }
        } else {
            (cheap, "recorded search settings")
        }
    };
    if let Some(n) = args.simulations {
        config.simulations = n;
    }
    config.validate()?;
    let game = pos.game;
    let mut prefix = sgf::Record {
        plays: game.record().to_vec(),
        ..Default::default()
    };
    prefix
        .root
        .iter_mut()
        .find(|(name, _)| name == "SZ")
        .unwrap()
        .1 = vec![game.board().size().to_string()];
    prefix.set_komi(game.komi())?;
    let prefix = sgf::encode_record(&prefix)?;
    let mut evaluator =
        OnnxEvaluator::load(&args.model, args.ort_library.as_deref(), 1, args.device)?;
    evaluator.configure_features(1, 0)?;
    let mut rng = StdRng::seed_from_u64(args.seed);
    let (result, frames) =
        trace_neural_search(&game, &config, &mut evaluator, &mut rng, root_noise)?;
    let temperature = config.move_temperature(args.ply, game.board().size());
    let chosen = result.sample(temperature, &mut rng).index();
    let mut visits = result.policy;
    visits.sort_by_key(|v| std::cmp::Reverse(v.visits));
    let policy: Vec<_> = visits
        .iter()
        .map(|v| (v.action.index(), v.visits))
        .collect();
    let recorded = record.plays.get(args.ply).copied().map(play_action);
    let recorded_policy = pos.policy.map(|p| {
        p.into_iter()
            .map(|v| (v.action, v.visits))
            .collect::<Vec<_>>()
    });
    let report = json!({
        "sgf": args.sgf, "ply": args.ply, "prefix": prefix, "frames": frames,
        "size": game.board().size(), "komi": game.komi(), "radius": game.board().stone_radius(),
        "black_to_move": game.on_move() == Color::Black,
        "model": args.model, "model_id": evaluator.model_id(), "recorded_model_id": metadata.get("model"),
        "device": args.device.name(), "seed": args.seed, "game_seed": metadata.get("seed"),
        "mode": mode, "config": config, "root_noise": root_noise, "temperature": temperature,
        "chosen": chosen, "policy": policy, "recorded": recorded, "recorded_policy": recorded_policy,
    });
    let inline = serde_json::to_string(&report)?.replace('<', "\\u003c");
    let page = include_str!("page.html").replacen("__SEARCH_DATA_JSON__", &inline, 1);
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&args.output)?;
    fs::write(args.output.join("continugo-viewer.js"), viewer)?;
    fs::write(
        args.output.join("trace.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    let index = args.output.join("index.html");
    fs::write(&index, page)?;
    println!("{} — {} search events", index.display(), frames.len());
    Ok(())
}
