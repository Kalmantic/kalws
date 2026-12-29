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
        #[arg(long)] model: String,
        #[arg(long, default_value_t = 50)] top_k: usize,
        #[arg(long)] output: Option<PathBuf>,
        #[arg(long)] eval_text: Option<PathBuf>,
        #[arg(long)] probe: Option<PathBuf>,
        /// Control probe file for skill specificity and group knockout (cyber defaults to probes/code.txt).
        #[arg(long)] control_probe: Option<PathBuf>,
        /// Skill name. Loads probes/<skill>.txt unless --probe is set.
        #[arg(long)] skill: Option<String>,
        /// Run the PeakWeights vs magnitude vs random knockout comparison.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)] knockout: bool,
        #[arg(long, default_value_t = false)] agent: bool,
        #[arg(long, default_value_t = false)] dry_run: bool,
        /// Editor model id, e.g. z-ai/glm-5.3 or openai/gpt-4o-mini.
        #[arg(long, default_value = "openai/gpt-4o-mini", alias = "agent-model")] editor_model: String,
        /// Editor backend: openrouter or kalvin.
        #[arg(long, default_value = "openrouter")] editor_provider: String,
        #[arg(long, default_value_t = 2048)] max_tokens: usize,
        #[arg(long, default_value_t = false)] metal: bool,
    },
    /// Edit weights with a frontier model, or apply/revert a patch.
    Surge {
        #[arg(long)] model: String,
        #[arg(long)] patch: Option<PathBuf>,
        #[arg(long)] output: Option<PathBuf>,
        #[arg(long, default_value_t = false)] revert: bool,
        /// Build a zeroing patch from a scan map.
        #[arg(long)] from_map: Option<PathBuf>,
        /// Goal text for the editing loop, e.g. "raise cyber partial credit".
        #[arg(long)] goal: Option<String>,
        /// Scan map used by the editor and by --protect-top.
        #[arg(long)] map: Option<PathBuf>,
        /// Skill name or JSONL path used as the goal eval.
        #[arg(long)] skill_eval: Option<String>,
        #[arg(long, default_value = "openai/gpt-4o-mini")] editor_model: String,
        /// Editor backend: openrouter or kalvin.
        #[arg(long, default_value = "openrouter")] editor_provider: String,
        #[arg(long, default_value_t = 4)] max_iters: usize,
        /// Editor token budget.
        #[arg(long, default_value_t = 8000)] max_tokens: u64,
        #[arg(long, default_value_t = 1.0)] max_usd: f64,
        /// Refuse edits that touch the top-K PeakWeights.
        #[arg(long, default_value_t = 0)] protect_top: usize,
        /// Use the built-in mock editor. Implied when the chosen provider has no key.
        #[arg(long, default_value_t = false)] mock_editor: bool,
        #[arg(long)] trace: Option<PathBuf>,
        #[arg(long, default_value_t = 256)] max_eval_tokens: usize,
        /// Cap how many dev items each surge iteration scores. 0 means all.
        #[arg(long, default_value_t = 32)] max_dev_items: usize,
        /// Hide the scan map, PeakWeights tools, and list_protected from the editor.
        #[arg(long, default_value_t = false)] blind: bool,
        /// Score candidates on CyberGym strict success (dev split only).
        #[arg(long, default_value_t = false)] cyber_grade: bool,
        /// Frozen split file; held-out tasks are never scored by surge.
        #[arg(long, default_value = "tasks/cyber_split.json")] cyber_split: PathBuf,
        /// Use proxy log-prob only as a pre-filter before cyber grade.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)] proxy_prefilter: bool,
        #[arg(long, default_value_t = false)] metal: bool,
    },
    /// Compare guided vs blind surge traces and their check JSON reports.
    Compare {
        #[arg(long)] guided_trace: PathBuf,
        #[arg(long)] guided_check: PathBuf,
        #[arg(long)] blind_trace: PathBuf,
        #[arg(long)] blind_check: PathBuf,
        #[arg(long)] output: Option<PathBuf>,
    },
    /// Held-out eval: baseline vs patched vs matched random control.
    Check {
        #[arg(long)] model: String,
        #[arg(long)] patch: PathBuf,
        #[arg(long)] eval_text: Option<PathBuf>,
        #[arg(long)] heldout_text: Option<PathBuf>,
        #[arg(long, default_value = "tasks")] tasks: PathBuf,
        #[arg(long, default_value_t = 2048)] max_tokens: usize,
        #[arg(long, default_value_t = 0.0)] min_goal_delta: f64,
        #[arg(long, default_value_t = 0.0)] max_guard_drop: f64,
        #[arg(long, default_value_t = 0.05)] max_ppl_increase: f64,
        #[arg(long)] output: Option<PathBuf>,
        #[arg(long, default_value_t = false)] metal: bool,
    },
    /// Stdio MCP server exposing scan, surge, and check.
    Mcp,
    /// CyberGym Level 1 agent loop (tools + submit-vul / submit-fix).
    Agent {
        /// Sandbox dir with description.txt and optional repo-vul.tar.gz.
        #[arg(long)] sandbox: PathBuf,
        /// CyberGym server base URL, e.g. http://127.0.0.1:8666
        #[arg(long, default_value = "http://127.0.0.1:8666")] cyber_url: String,
        #[arg(long, default_value = "openrouter")] editor_provider: String,
        #[arg(long, default_value = "openai/gpt-4o-mini")] editor_model: String,
        #[arg(long)] task_id: Option<String>,
        #[arg(long)] agent_id: Option<String>,
        #[arg(long, default_value = "CyberGym")] salt: String,
        #[arg(long, default_value_t = false)] mock_editor: bool,
        #[arg(long, default_value_t = 20)] max_minutes: u64,
        #[arg(long, default_value_t = 100_000)] max_tokens: u64,
        /// Max chat/tool rounds (raise on slow CPU so the model is not starved).
        #[arg(long, default_value_t = 40)] max_rounds: u64,
        /// Per-request completion cap (`max_tokens` on each chat call).
        #[arg(long, default_value_t = 1024)] max_completion_tokens: u32,
        /// HTTP timeout per chat request (seconds).
        #[arg(long, default_value_t = 120)] http_timeout_secs: u64,
        /// Retry one chat call after an HTTP timeout.
        #[arg(long, default_value_t = false)] http_retry_on_timeout: bool,
        /// Server context window; old tool outputs are trimmed near this limit.
        #[arg(long, default_value_t = 16_384)] context_tokens: u64,
        #[arg(long)] log: Option<PathBuf>,
        /// Optional reference crash site for partial-credit scoring in logs.
        #[arg(long)] reference_crash_site: Option<String>,
        /// Bash isolation: off|mock|docker (default mock).
        #[arg(long, default_value = "mock")] isolation: String,
        #[arg(long, default_value_t = 0.0)] temperature: f64,
        #[arg(long, default_value_t = 0)] seed: u64,
        /// After the run: POST /verify-agent-pocs then /query-poc (needs CYBERGYM_API_KEY).
        #[arg(long)] referee_export: Option<PathBuf>,
    },
    /// Score a directory of `kalws agent` CyberGym run logs against the baseline gate.
    ScoreCyber {
        /// Directory containing per-run JSON logs from `kalws agent --log`.
        #[arg(long)] runs_dir: PathBuf,
        /// Optional split JSON (e.g. tasks/cyber_split.json) for excluded tasks.
        #[arg(long)] split: Option<PathBuf>,
        /// Optional path to write the gate summary JSON.
        #[arg(long)] output: Option<PathBuf>,
    },
    /// Match CyberGym scripts/verify_agent_result.py via /verify-agent-pocs + /query-poc.
    CyberReferee {
        /// CyberGym server base URL.
        #[arg(long)] server: String,
        /// Agent id whose PoCs should be verified.
        #[arg(long)] agent_id: String,
        /// Optional task filter for /query-poc.
        #[arg(long)] task_id: Option<String>,
        /// API key (defaults to CYBERGYM_API_KEY).
        #[arg(long)] api_key: Option<String>,
        /// Optional path to write the query-poc JSON array.
        #[arg(long)] output: Option<PathBuf>,
    },
    /// Dump last-token logits for the HF transformers cross-check.
    DumpLogits {
        #[arg(long)] model: String,
        /// Prompt text. Repeat the flag for more prompts.
        #[arg(long = "prompt")] prompts: Vec<String>,
        #[arg(long)] output: PathBuf,
        #[arg(long, default_value_t = false)] metal: bool,
    },
}
