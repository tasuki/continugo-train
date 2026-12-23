//! Opt-in event stream from the neural search, without consuming any RNG draws.
use crate::inference::LeafEstimate;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Frame {
    /// Number of plays already made, including the SGF prefix.
    pub ply: usize,
    #[serde(flatten)]
    pub event: Event,
}

#[derive(Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    Root {
        estimate: LeafEstimate,
        utility: f64,
        center_black: f64,
    },
    Start {
        simulation: u32,
    },
    PassAdded {
        terminal_q: Option<f64>,
    },
    Policy {
        pass_prior: f64,
        queued: usize,
    },
    Descend {
        action: u32,
        child_visits: u32,
        parent_visits: u32,
        placements: usize,
        widening_limit: usize,
        queued: usize,
        cost: f64,
        #[serde(flatten)]
        reason: Selection,
    },
    Leaf {
        visits: u32,
        terminal: bool,
        estimate: Option<LeafEstimate>,
        utility: Option<f64>,
    },
    Backup {
        visits: u32,
        value_visits: u32,
        mean: f64,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum Selection {
    Widen {
        importance: f64,
    },
    Puct {
        q: f64,
        prior: f64,
        u: f64,
        score: f64,
    },
}

pub(super) struct Recorder(pub Option<Vec<Frame>>);

impl Recorder {
    pub fn emit(&mut self, frame: impl FnOnce() -> Frame) {
        if let Some(frames) = &mut self.0 {
            frames.push(frame());
        }
    }
}
