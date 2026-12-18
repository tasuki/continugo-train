//! Recorded behavioral diagnostics; no inference and no changes to search.
//! Geometric small-eye fills include harmless plays, not just self-killing.
//! Final Benson leftovers use only naturally completed games.

use continugo_analysis::{SmallEyeAnalysis, opposing_stones_in_vital_regions};
use continugo_rules::{Board, Game, Play, sgf};
use serde::Serialize;

pub const VERSION: u32 = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Counts {
    pub moves: usize,
    pub eye_fills: usize,
    pub passes: usize,
}

impl Counts {
    fn add(&mut self, eye: bool, pass: bool) {
        self.moves += 1;
        self.eye_fills += usize::from(eye);
        self.passes += usize::from(pass);
    }
}

#[derive(Debug, Serialize)]
pub struct Behavior {
    pub version: u32,
    pub board_size: i32,
    pub moves: usize,
    pub annotated_moves: usize,
    pub all: Counts,
    pub losing: Counts,
    pub winning: Counts,
    /// None for resignations/truncations: only naturally finished positions count.
    pub final_benson_stones: Option<usize>,
}

fn property<'a>(properties: &'a [sgf::Property], name: &str) -> Result<Option<&'a str>, String> {
    let matching: Vec<_> = properties.iter().filter(|(key, _)| key == name).collect();
    match matching.as_slice() {
        [] => Ok(None),
        [(_, values)] if values.len() == 1 => Ok(Some(&values[0])),
        _ => Err(format!("{name} must occur once with one value")),
    }
}

fn recorded_win(properties: &[sgf::Property]) -> Result<Option<f64>, String> {
    let Some(comment) = property(properties, "C")? else {
        return Ok(None);
    };
    if !comment.trim_start().starts_with('{') {
        return Ok(None);
    }
    let comment: serde_json::Value =
        serde_json::from_str(comment).map_err(|error| format!("invalid move comment: {error}"))?;
    match comment.get("win_pct") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|value| value.is_finite() && (0.0..=100.0).contains(value))
            .map(Some)
            .ok_or_else(|| "invalid recorded win_pct".into()),
    }
}

pub fn audit(text: &str) -> Result<Behavior, String> {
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
        .map_err(|error| format!("invalid SZ: {error}"))?;
    let mut game = Game::new(Board::new(size)?).with_komi(record.komi()?)?;
    let mut result = Behavior {
        version: VERSION,
        board_size: size,
        moves: record.plays.len(),
        annotated_moves: 0,
        all: Counts::default(),
        losing: Counts::default(),
        winning: Counts::default(),
        final_benson_stones: None,
    };
    for (ply, (&play, properties)) in record.plays.iter().zip(&record.move_properties).enumerate() {
        let win = recorded_win(properties).map_err(|error| format!("move {}: {error}", ply + 1))?;
        // Authoritative replay permits recorded ko recaptures, unlike live play.
        let next = game
            .replay(play)
            .map_err(|error| format!("move {}: {error}", ply + 1))?;
        let pass = matches!(play, Play::Pass(_));
        let eye = match play {
            Play::Place(stone) => {
                next.position().stones().len() == game.position().stones().len() + 1
                    && SmallEyeAnalysis::new(game.position())
                        .fills_small_eye(stone.color, stone.spot)
            }
            Play::Pass(_) => false,
        };
        result.all.add(eye, pass);
        if let Some(win) = win {
            result.annotated_moves += 1;
            if win <= 5.0 {
                result.losing.add(eye, pass);
            }
            if win >= 95.0 {
                result.winning.add(eye, pass);
            }
        }
        game = next;
    }
    if game.is_finished() {
        result.final_benson_stones = Some(opposing_stones_in_vital_regions(game.position()).len());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use continugo_rules::Spot;

    #[test]
    fn exact_boundary_strata_and_real_eye_fills_use_decoded_comments() {
        let mut game = Game::new(Board::new(3).unwrap());
        for (x, y) in [
            (498, 166),
            (830, 166),
            (166, 498),
            (498, 498),
            (830, 498),
            (166, 830),
            (498, 830),
        ] {
            game = game.play(Spot { x, y }).unwrap().pass().unwrap();
        }
        game = game
            .play(Spot { x: 166, y: 166 })
            .unwrap()
            .pass()
            .unwrap()
            .pass()
            .unwrap();
        let mut record = sgf::decode_record(&sgf::encode(game.record()).unwrap()).unwrap();
        record.root.retain(|(name, _)| name != "SZ");
        record.root.push(("SZ".into(), vec!["3".into()]));
        record.move_properties[14].push((
            "C".into(),
            vec![r#"{"win_pct":5,"note":"[quoted] ; node"}"#.into()],
        ));
        record.move_properties[15].push(("C".into(), vec![r#"{"win_pct":95}"#.into()]));
        let result = audit(&sgf::encode_record(&record).unwrap()).unwrap();
        assert_eq!(result.moves, 17);
        assert_eq!(result.all.passes, 9);
        assert_eq!(result.annotated_moves, 2);
        assert_eq!(
            result.losing,
            Counts {
                moves: 1,
                eye_fills: 1,
                passes: 0
            }
        );
        assert_eq!(
            result.winning,
            Counts {
                moves: 1,
                eye_fills: 0,
                passes: 1
            }
        );
    }

    #[test]
    fn missing_estimates_do_not_become_losing_or_winning() {
        let result =
            audit(r#"(;FF[9071]GM[9071]SZ[9];B[]C[{"win_pct":null}];W[]C[free text])"#).unwrap();
        assert_eq!(
            result.all,
            Counts {
                moves: 2,
                eye_fills: 0,
                passes: 2
            }
        );
        assert_eq!(result.annotated_moves, 0);
        assert_eq!(result.losing.moves, 0);
        assert_eq!(result.winning.moves, 0);
        for bad in ["-1", "101", "\"5\""] {
            assert!(
                audit(&format!(
                    r#"(;FF[9071]GM[9071]SZ[9];B[]C[{{"win_pct":{bad}}}])"#
                ))
                .is_err()
            );
        }
    }

    #[test]
    fn final_benson_counts_only_uncertified_stones_in_opponent_vital_regions() {
        // Real final positions cover living opponents in non-vital regions,
        // singleton leftovers, and leftovers belonging to larger chains.
        for (text, expected) in [
            (include_str!("../tests/fixtures/benson/r15-game-1.sgf"), 0),
            (include_str!("../tests/fixtures/benson/r15-game-66.sgf"), 3),
            (include_str!("../tests/fixtures/benson/r15-game-68.sgf"), 4),
            (include_str!("../tests/fixtures/benson/r15-game-70.sgf"), 1),
        ] {
            assert_eq!(audit(text).unwrap().final_benson_stones, Some(expected));
        }
        let mut record =
            sgf::decode_record(include_str!("../tests/fixtures/benson/r15-game-70.sgf")).unwrap();
        record.plays.pop();
        record.move_properties.pop();
        assert_eq!(
            audit(&sgf::encode_record(&record).unwrap())
                .unwrap()
                .final_benson_stones,
            None
        );
        assert_eq!(
            audit("(;FF[9071]GM[9071]SZ[9];B[];W[])")
                .unwrap()
                .final_benson_stones,
            Some(0)
        );
    }

    #[test]
    fn captures_are_not_counted_as_noncapturing_fills_and_illegal_records_fail() {
        let mut game = Game::new(Board::new(3).unwrap());
        game = game.play(Spot { x: 498, y: 166 }).unwrap();
        game = game.play(Spot { x: 166, y: 166 }).unwrap();
        game = game.play(Spot { x: 166, y: 498 }).unwrap();
        assert_eq!(game.position().stones().len(), 2);
        let text = sgf::encode(game.record())
            .unwrap()
            .replace("SZ[13]", "SZ[3]");
        assert_eq!(audit(&text).unwrap().all.eye_fills, 0);
        assert!(audit("(;FF[9071]GM[9071]SZ[9];W[])").is_err());
        assert!(audit("(;FF[9071]GM[9071]SZ[9]AB[bbbb];B[])").is_err());
    }
}
