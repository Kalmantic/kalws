//! kalws CLI entry point.

use clap::Parser;
use kalws::check::{run_check, CheckArgs};
use kalws::cli::{Cli, Command};
use kalws::scan::{run_scan, ScanArgs};
use kalws::surge::{run_surge, SurgeArgs};

fn main() {
    if let Err(err) = real_main() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn real_main() -> kalws::error::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Scan {
            model,
            top_k,
            output,
            eval_text,
            probe,
            knockout,
            agent,
            dry_run,
            agent_model,
            max_tokens,
            metal,
        } => {
            run_scan(ScanArgs {
                model,
                top_k,
                output,
                eval_text,
                probe,
                knockout,
                agent,
                dry_run,
                agent_model,
                max_tokens,
                metal,
            })?;
        }
        Command::Surge {
            model,
            patch,
            output,
            revert,
            from_map,
        } => {
            run_surge(SurgeArgs {
                model,
                patch,
                output,
                revert,
                make_zero_map: from_map,
            })?;
        }
        Command::Check {
            model,
            patch,
            eval_text,
            max_tokens,
            metal,
        } => {
            run_check(CheckArgs {
                model,
                patch,
                eval_text,
                max_tokens,
                metal,
            })?;
        }
    }
    Ok(())
}
