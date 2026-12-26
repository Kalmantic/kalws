//! Find tensors in a single-file or sharded safetensors checkpoint.

use std::path::{Path, PathBuf};

use crate::error::{KalwsError, Result};
use crate::hub::safetensors_paths;

/// Bytes of the shard that holds `name`.
pub fn shard_bytes_for(model_dir: &Path, name: &str) -> Result<Vec<u8>> {
    let single = model_dir.join("model.safetensors");
    if single.exists() {
        return Ok(std::fs::read(single)?);
    }
    for path in safetensors_paths(model_dir)? {
        let bytes = std::fs::read(&path)?;
        let st = safetensors::SafeTensors::deserialize(&bytes)
            .map_err(|e| KalwsError::msg(format!("safetensors: {e}")))?;
        if st.tensor(name).is_ok() {
            return Ok(bytes);
        }
    }
    Err(KalwsError::msg(format!(
        "tensor {name} not found in {}",
        model_dir.display()
    )))
}

/// True when the folder uses HF shard files instead of `model.safetensors`.
pub fn is_sharded(model_dir: &Path) -> bool {
    !model_dir.join("model.safetensors").exists()
        && safetensors_paths(model_dir).map(|p| !p.is_empty()).unwrap_or(false)
}

/// Copy every `*.safetensors` from `from` into `to`.
pub fn copy_shards(from: &Path, to: &Path) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(to)?;
    let mut out = Vec::new();
    for path in safetensors_paths(from)? {
        let dest = to.join(path.file_name().unwrap());
        std::fs::copy(&path, &dest)?;
        out.push(dest);
    }
    Ok(out)
}
