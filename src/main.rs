//! kalws CLI entry point.

use clap::Parser;
use kalws::agent::{run_agent, AgentArgs};
use kalws::check::{run_check, CheckArgs};
use kalws::cli::{Cli, Command};
use kalws::compare::run_compare;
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
            model, top_k, output, eval_text, probe, control_probe, skill,
            knockout, agent, dry_run, editor_model, editor_provider, max_tokens, metal,
        } => {
            run_scan(ScanArgs {
                model, top_k, output, eval_text, probe, control_probe, skill,
                knockout, agent, dry_run, editor_model, editor_provider, max_tokens, metal,
            })?;
        }
        Command::Surge {
            model,
            patch,
            output,
            revert,
            from_map,
            goal,
            map,
            skill_eval,
            editor_model,
            editor_provider,
            max_iters,
            max_tokens,
            max_usd,
            protect_top,
            mock_editor,
            trace,
            max_eval_tokens,
            max_dev_items,
            blind,
            cyber_grade,
            cyber_split,
            proxy_prefilter,
            metal,
        } => {
            run_surge(SurgeArgs {
                model,
                patch,
                output,
                revert,
                make_zero_map: from_map,
                goal,
                map,
                skill_eval,
                editor_model,
                editor_provider,
                max_iters,
                max_tokens,
                max_usd,
                protect_top,
                mock_editor,
                trace,
                max_eval_tokens,
                max_dev_items,
                blind,
                cyber_grade,
                cyber_split: Some(cyber_split),
                proxy_prefilter,
                metal,
            })?;
        }
        Command::Compare {
            guided_trace,
            guided_check,
            blind_trace,
            blind_check,
            output,
        } => {
            run_compare(
                &guided_trace,
                &guided_check,
                &blind_trace,
                &blind_check,
                output.as_deref(),
            )?;
        }
        Command::Check {
            model,
            patch,
            eval_text,
            heldout_text,
            tasks,
            max_tokens,
            min_goal_delta,
            max_guard_drop,
            max_ppl_increase,
            output,
            metal,
        } => {
            run_check(CheckArgs {
                model,
                patch,
                eval_text,
                heldout_text,
                tasks,
                max_tokens,
                min_goal_delta,
                max_guard_drop,
                max_ppl_increase,
                output,
                metal,
            })?;
        }
        Command::Mcp => {
            kalws::mcp::serve_stdio()?;
        }
        Command::Agent {
            sandbox,
            cyber_url,
            editor_provider,
            editor_model,
            task_id,
            agent_id,
            salt,
            mock_editor,
            max_minutes,
            max_tokens,
            max_rounds,
            log,
            reference_crash_site,
            isolation,
            temperature,
            seed,
            referee_export,
        } => {
            run_agent(AgentArgs {
                sandbox,
                cyber_url,
                endpoint_provider: editor_provider,
                model: editor_model,
                task_id,
                agent_id,
                salt,
                mock_editor,
                max_minutes,
                max_tokens,
                max_rounds,
                log_path: log,
                reference_crash_site,
                isolation: kalws::agent::Isolation::parse(&isolation)?,
                temperature,
                seed,
                referee_export,
            })?;
        }
        Command::ScoreCyber {
            runs_dir,
            split,
            output,
        } => {
            kalws::cyber::run_score_cyber(&runs_dir, split.as_deref(), output.as_deref())?;
        }
        Command::CyberReferee { server, agent_id, task_id, api_key, output } => {
            let api_key = api_key
                .or_else(|| std::env::var("CYBERGYM_API_KEY").ok())
                .unwrap_or_default();
            kalws::cyber::run_referee(&kalws::cyber::RefereeArgs {
                server, agent_id, api_key, task_id, output,
            })?;
        }
        Command::DumpLogits { model, prompts, output, metal } => {
            let prompts = if prompts.is_empty() {
                vec![
                    "The capital of France is".into(),
                    "def add(a, b):".into(),
                    "memcpy overflow in parse_header".into(),
                ]
            } else {
                prompts
            };
            kalws::dump_logits::dump_logits(&model, &prompts, &output, metal)?;
        }
    }
    Ok(())
}
