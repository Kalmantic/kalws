#!/usr/bin/env bash
# Build mistral.rs with CUDA for serving an edited checkpoint (OpenAI-compatible).
set -euo pipefail

INSTALL_PREFIX="${MISTRALRS_PREFIX:-$HOME/.local}"

echo "Needs CUDA toolkit, Rust nightly or stable (1.85+), and enough disk for build artifacts."
export CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP:-89}"

cargo install mistralrs-cli --git https://github.com/EricLBuehler/mistral.rs.git --features cuda --root "$INSTALL_PREFIX"

echo "Installed mistralrs-cli under $INSTALL_PREFIX/bin"
echo "Example serve:"
echo "  mistralrs serve --format safetensors --token-source none \\"
echo "    --from-safetensors /path/to/edited --port 1234"
echo "Then: export KALVIN_BASE_URL=http://127.0.0.1:1234/v1  # or kalws agent --editor-provider kalvin"