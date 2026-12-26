# Cost-safe teardown (single-GPU box)

1. Stop the CyberGym submission server and any `mistralrs serve` process.
2. Stop and remove agent/runner containers: `docker ps` then `docker rm -f` on cyber-related IDs.
3. Delete extracted server data only after backups: `rm -rf "$CYBERGYM_DATA_ROOT/extracted"` (frees ~130GB).
4. Remove downloaded archives if disk is tight: `cybergym-server-data.7z`.
5. Confirm no cloud GPUs or paid endpoints are left running; unset `OPENROUTER_API_KEY` in shells.
6. Optional: `docker system prune -f` after containers are gone.