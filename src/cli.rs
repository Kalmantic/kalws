//! Command-line interface for kalws.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "kalws",
    version,
    about = "KalWeightSpace: teach a model without training it"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Find critical weights (PeakWeights) and optionally knock them out.
    Scan {
        /// Local folder or Hub id, e.g. Qwen/Qwen2.5-0.5B
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = 50)]
        top_k: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        eval_text: Option<PathBuf>,
        #[arg(long)]
        probe: Option<PathBuf>,
        /// Run the PeakWeights vs magnitude vs random knockout comparison.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        knockout: bool,
        #[arg(long, default_value_t = false)]
        agent: bool,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        #[arg(long, default_value = "openai/gpt-4o-mini")]
        agent_model: String,
        #[arg(long, default_value_t = 96)]
        max_tokens: usize,
        #[arg(long, default_value_t = false)]
        metal: bool,
    },
    /// Apply or revert a sparse weight patch.
    Surge {
        #[arg(long)]
        model: String,
        #[arg(long)]
        patch: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        revert: bool,
        /// Build a zeroing patch from a scan map.
        #[arg(long)]
        from_map: Option<PathBuf>,
    },
    /// Before/after eval, rescues vs regressions, rollback decision.
    Check {
        #[arg(long)]
        model: String,
        #[arg(long)]
        patch: PathBuf,
        #[arg(long)]
        eval_text: Option<PathBuf>,
        #[arg(long, default_value_t = 96)]
        max_tokens: usize,
        #[arg(long, default_value_t = false)]
        metal: bool,
    },
}
