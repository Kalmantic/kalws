//! Resolve a local model folder or download a Hugging Face repo.

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{KalwsError, Result};

/// Turn `--model` into a local directory.
/// A path that already exists is used as-is.
/// A Hub id such as `Qwen/Qwen2.5-0.5B` is downloaded into the cache.
pub fn resolve_model(spec: &str) -> Result<PathBuf> {
    let as_path = Path::new(spec);
    if as_path.is_dir() {
        return Ok(as_path.to_path_buf());
    }
    if spec.contains('/') && !spec.starts_with('.') && !spec.starts_with('/') {
        return download_hub_model(spec);
    }
    Err(KalwsError::msg(format!(
        "model not found: {spec}. Pass a local folder or a Hub id like Qwen/Qwen2.5-0.5B"
    )))
}

fn cache_dir_for(repo: &str) -> PathBuf {
    let root = std::env::var("KALWS_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dirs_fallback().join("kalws").join("models"));
    root.join(repo.replace('/', "--"))
}

fn dirs_fallback() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache")
    } else {
        PathBuf::from(".cache")
    }
}

fn download_hub_model(repo: &str) -> Result<PathBuf> {
    let dir = cache_dir_for(repo);
    fs::create_dir_all(&dir)?;
    for name in ["config.json", "tokenizer.json"] {
        let dest = dir.join(name);
        if dest.exists() {
            continue;
        }
        let url = format!("https://huggingface.co/{repo}/resolve/main/{name}");
        eprintln!("downloading {url}");
        download_file(&url, &dest)?;
    }
    download_weights(repo, &dir)?;
    // tokenizer.json is required; some repos only ship vocab files.
    if !dir.join("tokenizer.json").exists() {
        return Err(KalwsError::msg(
            "this model has no tokenizer.json; point --model at a folder that does",
        ));
    }
    Ok(dir)
}

fn download_weights(repo: &str, dir: &Path) -> Result<()> {
    let single = dir.join("model.safetensors");
    if single.exists() || safetensors_paths(dir).is_ok() {
        return Ok(());
    }
    let url = format!("https://huggingface.co/{repo}/resolve/main/model.safetensors");
    if download_file(&url, &single).is_ok() {
        return Ok(());
    }
    let _ = fs::remove_file(&single);
    // Qwen3.5 ships sharded weights plus an index.
    let index_path = dir.join("model.safetensors.index.json");
    let index_url = format!("https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json");
    download_file(&index_url, &index_path)?;
    let index: serde_json::Value = serde_json::from_str(&fs::read_to_string(&index_path)?)?;
    let mut shards = std::collections::BTreeSet::new();
    if let Some(map) = index.get("weight_map").and_then(|m| m.as_object()) {
        for file in map.values().filter_map(|v| v.as_str()) {
            shards.insert(file.to_string());
        }
    }
    if shards.is_empty() {
        return Err(KalwsError::msg("model.safetensors.index.json has no weight_map"));
    }
    for name in shards {
        let dest = dir.join(&name);
        if dest.exists() {
            continue;
        }
        let shard_url = format!("https://huggingface.co/{repo}/resolve/main/{name}");
        eprintln!("downloading {shard_url}");
        download_file(&shard_url, &dest)?;
    }
    Ok(())
}

fn download_file(url: &str, dest: &Path) -> Result<()> {
    let mut req = ureq::get(url);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    let resp = req
        .call()
        .map_err(|e| KalwsError::msg(format!("download failed for {url}: {e}")))?;
    let tmp = dest.with_extension("part");
    let mut reader = resp.into_reader();
    let mut file = fs::File::create(&tmp)?;
    std::io::copy(&mut reader, &mut file)?;
    fs::rename(tmp, dest)?;
    Ok(())
}

/// List safetensors files in a model directory.
pub fn safetensors_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<_> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(KalwsError::msg(format!(
            "no safetensors in {}",
            dir.display()
        )));
    }
    Ok(files)
}
