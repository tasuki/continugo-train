//! Persistent JSON-lines move worker for the local browser server.
use clap::Parser;
use continugo_train::{
    inference::{InferenceDevice, OnnxEvaluator},
    replay::load_position,
    resignation::Streak,
    search::{SearchConfig, SearchParameters, search_neural},
    selfplay::MoveEvaluation,
};
use rand::{SeedableRng, rngs::StdRng};
use serde::Deserialize;
use serde_json::json;
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
};

#[derive(Parser)]
#[command(args_override_self = true)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    ort_library: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    device: InferenceDevice,
    #[arg(long)]
    simulations: u32,
    #[command(flatten)]
    search: SearchParameters,
    #[arg(long)]
    inference_threads: usize,
    #[arg(long)]
    feature_threads: usize,
    #[arg(long)]
    cache_bytes: usize,
}

#[derive(Deserialize)]
struct Request {
    sgf: String,
    ply: usize,
    simulations: Option<u32>,
}

fn resignation_streak(
    record: &continugo_rules::sgf::Record,
    ply: usize,
    color: continugo_rules::Color,
) -> Streak {
    // Only this branch's own-turn history counts; undo and retries share no state.
    let mut streak = Streak::default();
    for (play, properties) in record.plays.iter().zip(&record.move_properties).take(ply) {
        if play.color() == color {
            let pct = properties
                .iter()
                .find(|(key, _)| key == "C")
                .and_then(|(_, values)| values.first())
                .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                .and_then(|value| value["win_pct"].as_f64());
            streak.observe(pct);
        }
    }
    streak
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let config = args.search.config(args.simulations);
    config.validate()?;
    let mut evaluator = OnnxEvaluator::load(
        &args.model,
        args.ort_library.as_deref(),
        args.inference_threads,
        args.device,
    )?;
    evaluator.configure_features(args.feature_threads, args.cache_bytes)?;
    let mut rng = StdRng::from_os_rng();
    eprintln!("Model ready");
    for line in io::stdin().lock().lines() {
        let line = line?;
        let response = (|| -> Result<_, String> {
            let request: Request = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            let config = match request.simulations {
                Some(simulations @ 1..=1024) => SearchConfig {
                    simulations,
                    ..config.clone()
                },
                Some(_) => return Err("Simulations must be between 1 and 1024".into()),
                None => config.clone(),
            };
            let position = load_position(&request.sgf, request.ply)?;
            if position.game.is_finished() {
                return Err("Game is finished".into());
            }
            let record = continugo_rules::sgf::decode_record(&request.sgf)?;
            if record
                .root
                .iter()
                .any(|(key, values)| key == "RE" && values.iter().any(|v| v.ends_with("+R")))
            {
                return Err("Game ended by resignation".into());
            }
            let color = position.game.on_move();
            let mut streak = resignation_streak(&record, request.ply, color);
            let result = search_neural(&position.game, &config, &mut evaluator, &mut rng)?;
            let action = result.best(&mut rng);
            let child = action.apply(&position.game)?;
            let evaluation = MoveEvaluation::after_move(&child, Some(&mut evaluator))?;
            if let Some(resignation) = streak.after_candidate(&child, evaluation.win_pct)? {
                let result = if color == continugo_rules::Color::Black {
                    "W+R"
                } else {
                    "B+R"
                };
                return Ok(json!({
                    "resigned": true,
                    "result": result,
                    "move": null,
                    "comment": resignation,
                }));
            }
            let comment = evaluation.neural_comment(&result.policy)?;
            Ok(json!({
                "move": action.spot().map(|s| json!({"x": s.x, "y": s.y})),
                "comment": comment,
            }))
        })()
        .unwrap_or_else(|error| json!({"error": error}));
        println!("{response}");
        io::stdout().flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use continugo_rules::{Color, sgf};

    #[test]
    fn history_uses_only_played_own_turns_and_the_displayed_win_pct() {
        let record = sgf::decode_record(concat!(
            "(;FF[9071]GM[9071]SZ[9]",
            r#";B[bbbb]C[{"win_pct":0.9}];W[]"#,
            r#";B[cccc]C[{"win_pct":0.8}];W[]"#,
            r#";B[dddd]C[{"win_pct":0.7}];W[]"#,
            r#";B[eeee]C[{"win_pct":0.6}];W[]"#,
            r#";B[ffff]C[{"win_pct":1.0}];W[])"#,
        ))
        .unwrap();
        assert!(resignation_streak(&record, 8, Color::Black).observe(Some(0.9)));
        assert!(!resignation_streak(&record, 8, Color::White).observe(Some(0.9)));
        assert!(!resignation_streak(&record, 10, Color::Black).observe(Some(0.9)));
    }
}
