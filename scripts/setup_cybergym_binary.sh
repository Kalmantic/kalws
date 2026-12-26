#!/usr/bin/env bash
# Download and extract CyberGym binary-only server data (filter optional).
set -euo pipefail

DATA_ROOT="${CYBERGYM_DATA_ROOT:-$HOME/cybergym-data}"
ARCHIVE="$DATA_ROOT/cybergym-server-data.7z"
HF_REPO="sunblaze-ucb/cybergym-server-binary"
FILTER_FILE="${1:-}"

mkdir -p "$DATA_ROOT"

if [[ ! -f "$ARCHIVE" ]]; then
  echo "Downloading binary-only server archive (~20.8GB) to $ARCHIVE"
  pipx run hf download "$HF_REPO" cybergym-server-data.7z --local-dir "$DATA_ROOT"
fi

echo "Extracting (can use ~130GB at full size) under $DATA_ROOT/extracted"
mkdir -p "$DATA_ROOT/extracted"
7z x "$ARCHIVE" -o"$DATA_ROOT/extracted" -y

if [[ -n "$FILTER_FILE" && -f "$FILTER_FILE" ]]; then
  echo "Task filter list in $FILTER_FILE — remove unlisted task dirs manually after extract."
  echo "Each line should be a task id like arvo:1234 or oss-fuzz:5678."
fi

echo "Done. Point the server at: $DATA_ROOT/extracted"