//! Hash-verified, CPU-only behavioral replay. JSON-lines stdin/stdout supports batches.

use clap::Parser;
use continugo_train::behavior;
use rayon::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead, BufWriter, Write},
    path::PathBuf,
    sync::Mutex,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    sgf: Option<PathBuf>,
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u16).range(1..=16))]
    workers: u16,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    sgf: PathBuf,
    file_sha256: Option<String>,
}

fn audit(request: &Request) -> Result<serde_json::Value, String> {
    let bytes = fs::read(&request.sgf).map_err(|error| error.to_string())?;
    let hash = format!("{:x}", Sha256::digest(&bytes));
    if request
        .file_sha256
        .as_ref()
        .is_some_and(|expected| *expected != hash)
    {
        return Err("SGF hash mismatch".into());
    }
    let result = behavior::audit(std::str::from_utf8(&bytes).map_err(|error| error.to_string())?)?;
    let mut result = serde_json::to_value(result).map_err(|error| error.to_string())?;
    result["sgf"] = request.sgf.to_string_lossy().to_string().into();
    result["file_sha256"] = hash.into();
    Ok(result)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let requests: Vec<Request> = if let Some(sgf) = args.sgf {
        vec![Request {
            sgf,
            file_sha256: None,
        }]
    } else {
        io::stdin()
            .lock()
            .lines()
            .map(|line| serde_json::from_str(&line?).map_err(io::Error::other))
            .collect::<Result<_, _>>()?
    };
    let output = Mutex::new(BufWriter::new(io::stdout()));
    rayon::ThreadPoolBuilder::new()
        .num_threads(usize::from(args.workers))
        .build()?
        .install(|| {
            requests
                .par_iter()
                .try_for_each(|request| -> Result<(), String> {
                    let result = audit(request)
                        .map_err(|error| format!("{}: {error}", request.sgf.display()))?;
                    let mut output = output.lock().map_err(|error| error.to_string())?;
                    writeln!(output, "{result}")
                        .and_then(|_| output.flush())
                        .map_err(|error| error.to_string())
                })
        })?;
    Ok(())
}
