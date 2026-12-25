//! SHA-256 helpers. Maps and patches are tied to these hashes.

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::Result;

/// Hash raw bytes and return lowercase hex.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

/// Hash a file on disk, streaming so large checkpoints stay cheap.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Hash every `*.safetensors` file in a model directory, in name order.
/// The result is the model identity stored in a `.kws-map.json`.
pub fn sha256_model_dir(dir: &Path) -> Result<String> {
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .map(|s| s == "safetensors")
                .unwrap_or(false)
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(crate::error::KalwsError::msg(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    let mut hasher = Sha256::new();
    for path in files {
        hasher.update(path.file_name().unwrap().to_string_lossy().as_bytes());
        hasher.update(sha256_file(&path)?.as_bytes());
    }
    Ok(hex::encode(hasher.finalize()))
}
