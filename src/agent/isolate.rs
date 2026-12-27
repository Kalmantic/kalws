//! Bash isolation: confine cwd and block host networking from the shell.

use std::process::Command;

use crate::error::{KalwsError, Result};

/// How agent `bash` is sandboxed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isolation {
    /// Host bash with cwd only (legacy; not for real evals).
    Off,
    /// Reject network-looking commands; still host process (CI / mock).
    Mock,
    /// `docker run --network none` with a bind-mounted workdir.
    Docker,
}

impl Isolation {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "off" => Ok(Self::Off),
            "mock" => Ok(Self::Mock),
            "docker" => Ok(Self::Docker),
            other => Err(KalwsError::msg(format!(
                "unknown --isolation {other}; use off|mock|docker"
            ))),
        }
    }
}

/// Commands that clearly reach the network — blocked under Mock/Docker policy.
pub fn looks_networked(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    for tok in [
        "curl ", "wget ", "nc ", "ncat ", "socat ", "ssh ", "scp ", "ftp ", "telnet ",
        "curl\t", "wget\t",
    ] {
        if lower.contains(tok) {
            return true;
        }
    }
    lower.contains("|curl") || lower.contains("|wget") || lower.contains("://")
}

/// Build a Command for `bash -lc` under the chosen isolation.
pub fn bash_command(isolation: Isolation, workdir: &std::path::Path, command: &str) -> Result<Command> {
    if isolation != Isolation::Off && looks_networked(command) {
        return Err(KalwsError::msg(
            "bash blocked: network commands are not allowed in the agent sandbox",
        ));
    }
    match isolation {
        Isolation::Off | Isolation::Mock => {
            let mut c = Command::new("bash");
            c.arg("-lc").arg(command).current_dir(workdir);
            // Drop proxy env so accidental egress is harder even on Off/Mock.
            c.env_remove("http_proxy")
                .env_remove("https_proxy")
                .env_remove("HTTP_PROXY")
                .env_remove("HTTPS_PROXY")
                .env_remove("ALL_PROXY");
            Ok(c)
        }
        Isolation::Docker => {
            let wd = workdir
                .to_str()
                .ok_or_else(|| KalwsError::msg("workdir is not utf-8"))?;
            let mut c = Command::new("docker");
            // Submit stays on the host (Rust HTTP). Bash itself has no egress.
            c.args([
                "run",
                "--rm",
                "--network",
                "none",
                "-v",
                &format!("{wd}:{wd}"),
                "-w",
                wd,
                "kalws-agent-bash:local",
                "bash",
                "-lc",
                command,
            ]);
            Ok(c)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_curl_under_mock() {
        assert!(looks_networked("curl http://evil"));
        assert!(!looks_networked("ls -la"));
        assert!(bash_command(Isolation::Mock, std::path::Path::new("/tmp"), "wget x").is_err());
    }
}
