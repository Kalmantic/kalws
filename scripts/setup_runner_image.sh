#!/usr/bin/env bash
# Notes for a shared CyberGym runner image on a single-GPU box.
set -euo pipefail

cat <<'EOF'
Pull or build the CyberGym task runner image once per machine:

  docker pull cybergym/task-runner:latest   # if published for your cohort

Or build from sunblaze-ucb/cybergym per upstream README (Python server excluded from kalws).

The submission server should bind to the Docker host gateway, not 0.0.0.0. See CyberGym FAQ.

Agent containers need only task_data (repo-vul.tar.gz, description.txt, submit.sh) plus network
to the server port (default internal 8666 or your mapped port).
EOF